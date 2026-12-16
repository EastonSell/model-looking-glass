"""Bounded multi-prompt batch observatory runner and group-level aggregate statistics (#41).

Aggregates Phase 2 single-prompt analyses — Diff Logit Lens (#6), Triad (#7),
and Causal Patching Sweep (#9) — across N prompts with median/IQR and
group-level bootstrap confidence bands, without modifying any single-prompt
Phase 2 contract or mutating base/adapter weights.

Undefined / zero-denominator values (`None`) are NEVER converted to 0; they are
excluded from distribution summaries and reported explicitly via `valid_count`
and `null_count`.
"""
from __future__ import annotations

import csv
import io
import math
import random
import time

from .app_compare import require, run_compare
from .app_distill import MAX_SWEEP_POINTS, run_lens, run_sweep, run_triad
from .app_lens import _integer
from .qwen_trace import count_forward_hooks

SCHEMA_VERSION = "model-looking-glass-batch-observatory-v1"
MAX_BATCH_PROMPTS = 64
DEFAULT_MAX_PROMPTS = 32
MAX_BOOTSTRAP_RESAMPLES = 2000
DEFAULT_BOOTSTRAP_RESAMPLES = 200
MAX_RUNTIME_SECONDS = 300.0
DEFAULT_RUNTIME_SECONDS = 120.0
MAX_PROMPT_CHARS = 8192
MAX_GROUP_CHARS = 128
VALID_ANALYSES = ("diff_lens", "triad", "sweep")

DIFF_LENS_METRICS = (
    "kl_a_to_b",
    "kl_b_to_a",
    "js_divergence",
    "total_variation",
    "a_entropy",
    "b_entropy",
    "delta_entropy",
)
TRIAD_METRICS = ("alignment_cosine", "transfer_ratio", "orthogonal_drift_frac")
SWEEP_METRICS = (
    "js_restoration_pct",
    "tv_restoration_pct",
    "kl_before_after",
    "kl_to_donor",
    "edit_l2",
    "top_token_delta_prob",
)


def _quantile_linear(sorted_values, q):
    """Exact float64 linear-interpolation quantile (NumPy/Hyndman-Fan type 7)."""
    n = len(sorted_values)
    if n == 0:
        return None
    if n == 1:
        return float(sorted_values[0])
    pos = q * (n - 1)
    lo = int(math.floor(pos))
    hi = int(math.ceil(pos))
    if lo == hi:
        return float(sorted_values[lo])
    frac = pos - lo
    return float(sorted_values[lo] + frac * (sorted_values[hi] - sorted_values[lo]))


def summarize_values(entries, *, bootstrap_resamples=DEFAULT_BOOTSTRAP_RESAMPLES,
                     confidence_level=0.95, seed=0):
    """Summarize ``[(group_id, value_or_none), ...]`` with exact float64 stats.

    Null / nonfinite entries are excluded (never coerced to 0) and counted in
    ``null_count``.  Group-level bootstrap resamples distinct valid groups with
    replacement, retaining every prompt in each sampled cluster. Each replicate
    recomputes the same pooled-prompt median shown as the estimate.
    """
    total_count = len(entries)
    valid_vals = []
    by_group_vals = {}
    null_count = 0
    for group_id, raw in entries:
        if raw is None or type(raw) not in (int, float) or not math.isfinite(raw):
            null_count += 1
            continue
        val = float(raw)
        valid_vals.append(val)
        by_group_vals.setdefault(str(group_id), []).append(val)

    valid_count = len(valid_vals)
    valid_groups = sorted(by_group_vals.keys())
    valid_group_count = len(valid_groups)

    if valid_count == 0:
        return {
            "total_count": total_count,
            "valid_count": 0,
            "null_count": null_count,
            "valid_group_count": 0,
            "median": None,
            "q25": None,
            "q75": None,
            "iqr": None,
            "mean": None,
            "min": None,
            "max": None,
            "ci_low": None,
            "ci_high": None,
            "ci_level": float(confidence_level),
            "bootstrap_resamples": int(bootstrap_resamples),
            "bootstrap_unit": "group",
            "ci_note": "no finite non-null observations",
        }

    ordered = sorted(valid_vals)
    q25 = _quantile_linear(ordered, 0.25)
    med = _quantile_linear(ordered, 0.50)
    q75 = _quantile_linear(ordered, 0.75)
    mean_val = math.fsum(ordered) / valid_count

    ci_low, ci_high, ci_note = None, None, None
    if bootstrap_resamples > 0 and valid_group_count >= 2:
        clusters = [by_group_vals[g] for g in valid_groups]
        rng = random.Random(int(seed))
        g_count = len(clusters)
        boot_stats = []
        for _ in range(bootstrap_resamples):
            drawn = sorted(v for _ in range(g_count) for v in clusters[rng.randrange(g_count)])
            boot_stats.append(_quantile_linear(drawn, 0.50))
        boot_stats.sort()
        alpha = (1.0 - float(confidence_level)) / 2.0
        ci_low = _quantile_linear(boot_stats, alpha)
        ci_high = _quantile_linear(boot_stats, 1.0 - alpha)
    elif bootstrap_resamples == 0:
        ci_note = "bootstrap disabled (bootstrap_resamples=0)"
    else:
        ci_note = "requires at least 2 valid groups for group-level bootstrap CI"

    return {
        "total_count": total_count,
        "valid_count": valid_count,
        "null_count": null_count,
        "valid_group_count": valid_group_count,
        "median": med,
        "q25": q25,
        "q75": q75,
        "iqr": float(q75 - q25),
        "mean": mean_val,
        "min": ordered[0],
        "max": ordered[-1],
        "ci_low": ci_low,
        "ci_high": ci_high,
        "ci_level": float(confidence_level),
        "bootstrap_resamples": int(bootstrap_resamples),
        "bootstrap_unit": "group",
        "estimand": "pooled_prompt_median",
        "ci_note": ci_note,
    }


def _parse_prompts(raw_prompts, max_prompts):
    require(
        type(raw_prompts) is list and 1 <= len(raw_prompts) <= max_prompts,
        f"prompts must be a list of 1 to {max_prompts} items",
    )
    parsed = []
    for idx, item in enumerate(raw_prompts):
        if type(item) is str:
            text = item
            group_id = f"prompt-{idx}"
            item_id = f"p{idx}"
        elif type(item) is dict:
            unknown = set(item) - {"prompt", "group_id", "id"}
            require(not unknown, "unknown prompt entry key: " + ", ".join(sorted(unknown)))
            text = item.get("prompt")
            group_id = item.get("group_id") or f"prompt-{idx}"
            item_id = item.get("id") or f"p{idx}"
        else:
            raise ValueError(f"prompts[{idx}] must be a string or {{prompt, group_id?, id?}}")
        require(
            type(text) is str and bool(text.strip()) and len(text) <= MAX_PROMPT_CHARS,
            f"prompts[{idx}] must be a nonempty string of at most {MAX_PROMPT_CHARS} characters",
        )
        require(
            type(group_id) is str and 1 <= len(group_id.strip()) <= MAX_GROUP_CHARS,
            f"prompts[{idx}].group_id must be a nonempty string of at most {MAX_GROUP_CHARS} characters",
        )
        require(
            type(item_id) is str and 1 <= len(item_id.strip()) <= MAX_GROUP_CHARS,
            f"prompts[{idx}].id must be a nonempty string of at most {MAX_GROUP_CHARS} characters",
        )
        parsed.append({"id": item_id.strip(), "group_id": group_id.strip(), "prompt": text})
    return parsed


def batch_to_csv(report):
    """Render a batch observatory report as a flat RFC-4180 CSV string."""
    buf = io.StringIO()
    writer = csv.writer(buf)
    writer.writerow([
        "analysis", "group_scope", "layer", "site", "pair", "metric",
        "total_count", "valid_count", "null_count", "valid_group_count",
        "median", "q25", "q75", "iqr", "mean", "ci_low", "ci_high",
    ])

    def _emit_rows(analysis, rows, metric_keys, *, has_site=False, has_pair=False, scope="all"):
        for row in rows:
            layer = row.get("layer", "")
            site = row.get("site", "") if has_site else ""
            pair = f"{row['teacher']}->{row['student']}" if has_pair else ""
            metrics = row.get("metrics", {})
            for key in metric_keys:
                s = metrics.get(key)
                if not isinstance(s, dict):
                    continue
                writer.writerow([
                    analysis, scope, layer, site, pair, key,
                    s.get("total_count", ""), s.get("valid_count", ""),
                    s.get("null_count", ""), s.get("valid_group_count", ""),
                    "" if s.get("median") is None else f"{s['median']:.8g}",
                    "" if s.get("q25") is None else f"{s['q25']:.8g}",
                    "" if s.get("q75") is None else f"{s['q75']:.8g}",
                    "" if s.get("iqr") is None else f"{s['iqr']:.8g}",
                    "" if s.get("mean") is None else f"{s['mean']:.8g}",
                    "" if s.get("ci_low") is None else f"{s['ci_low']:.8g}",
                    "" if s.get("ci_high") is None else f"{s['ci_high']:.8g}",
                ])

    dl = report.get("diff_lens")
    if isinstance(dl, dict):
        _emit_rows("diff_lens", dl.get("layers", []), DIFF_LENS_METRICS)
        for grp, grp_rows in (dl.get("by_group") or {}).items():
            _emit_rows("diff_lens", grp_rows, DIFF_LENS_METRICS, scope=grp)
    tr = report.get("triad")
    if isinstance(tr, dict):
        _emit_rows("triad", tr.get("geometry", []), TRIAD_METRICS, has_site=True, has_pair=True)
    sw = report.get("sweep")
    if isinstance(sw, dict):
        _emit_rows("sweep", sw.get("points", []), SWEEP_METRICS, has_site=True)
    return buf.getvalue()


def run_batch_observatory(state, data):
    """Run bounded multi-prompt Diff Lens, Triad, and/or Causal Sweep aggregation."""
    allowed = {
        "prompts", "analyses",
        "condition_a", "condition_b",
        "anchor", "conditions",
        "layers", "sites",
        "target_condition", "alpha", "cumulative", "max_points",
        "bootstrap_resamples", "confidence_level", "seed",
        "max_prompts", "max_runtime_seconds",
        "label",
    }
    require(type(data) is dict and not set(data) - allowed, "Unknown batch observatory option")
    max_prompts = _integer(data.get("max_prompts", DEFAULT_MAX_PROMPTS), "max_prompts", 1, MAX_BATCH_PROMPTS)
    prompts = _parse_prompts(data.get("prompts"), max_prompts)

    analyses = data.get("analyses", ["diff_lens"])
    require(
        type(analyses) is list and len(analyses) >= 1
        and all(a in VALID_ANALYSES for a in analyses)
        and len(set(analyses)) == len(analyses),
        "analyses must be a nonempty list of distinct items from diff_lens, triad, sweep",
    )
    bootstrap_resamples = _integer(
        data.get("bootstrap_resamples", DEFAULT_BOOTSTRAP_RESAMPLES),
        "bootstrap_resamples", 0, MAX_BOOTSTRAP_RESAMPLES,
    )
    confidence_level = data.get("confidence_level", 0.95)
    require(
        type(confidence_level) in (int, float) and math.isfinite(confidence_level)
        and 0.5 <= float(confidence_level) < 1.0,
        "confidence_level must be in [0.5, 1.0)",
    )
    confidence_level = float(confidence_level)
    seed = _integer(data.get("seed", 0), "seed", 0, 2**31 - 1)

    max_runtime_seconds = data.get("max_runtime_seconds", DEFAULT_RUNTIME_SECONDS)
    require(
        type(max_runtime_seconds) in (int, float) and math.isfinite(max_runtime_seconds)
        and 0.0 < float(max_runtime_seconds) <= MAX_RUNTIME_SECONDS,
        f"max_runtime_seconds must be in (0, {MAX_RUNTIME_SECONDS}]",
    )
    max_runtime_seconds = float(max_runtime_seconds)

    if "diff_lens" in analyses or "sweep" in analyses:
        require(data.get("condition_a") is not None and data.get("condition_b") is not None,
                "condition_a and condition_b are required for diff_lens and sweep batch analyses")
    if "triad" in analyses:
        require(data.get("anchor") is not None and data.get("conditions") is not None,
                "anchor and conditions are required for triad batch analysis")

    # Preserve existing single-prompt comparison state so batch runs never corrupt it.
    prior_comparison = getattr(state, "comparison", None)
    started = time.monotonic()

    dl_samples = {}         # layer -> metric -> [(group_id, val)]
    dl_group_samples = {}   # group_id -> layer -> metric -> [(group_id, val)]
    triad_samples = {}      # (layer, site, teacher, student) -> metric -> [(group_id, val)]
    sweep_samples = {}      # (layer, site) -> metric -> [(group_id, val)]

    prompt_summaries = []
    max_vram_observed = None
    stopped_early_reason = None
    hooks_verified_zero = True

    def _track_vram(res):
        nonlocal max_vram_observed
        v = res.get("vram_bytes") if isinstance(res, dict) else None
        if isinstance(v, int) and (max_vram_observed is None or v > max_vram_observed):
            max_vram_observed = v

    try:
        for idx, item in enumerate(prompts):
            elapsed = time.monotonic() - started
            if idx > 0 and elapsed >= max_runtime_seconds:
                stopped_early_reason = (
                    f"runtime cap reached ({elapsed:.2f}s >= {max_runtime_seconds:.2f}s) "
                    f"after {idx}/{len(prompts)} prompts"
                )
                break

            gid = item["group_id"]
            p_summary = {"id": item["id"], "group_id": gid, "prompt_chars": len(item["prompt"])}

            if "diff_lens" in analyses:
                cmp_req = {
                    "prompt": item["prompt"],
                    "condition_a": data["condition_a"],
                    "condition_b": data["condition_b"],
                    "layers": data.get("layers", "all"),
                    "targets": list(dict.fromkeys([*(data.get("sites") or ["block"]), "block"])),
                }
                cmp_res = run_compare(state, cmp_req)
                _track_vram(cmp_res)
                lens_res = run_lens(state, {"compare_id": cmp_res["compare_id"]})
                p_summary["diff_lens_layers"] = len(lens_res["layers"])
                for row in lens_res["layers"]:
                    layer = int(row["layer"])
                    bucket = dl_samples.setdefault(layer, {k: [] for k in DIFF_LENS_METRICS})
                    gbucket = dl_group_samples.setdefault(gid, {}).setdefault(layer, {k: [] for k in DIFF_LENS_METRICS})
                    delta_h = (
                        None if row.get("a_entropy") is None or row.get("b_entropy") is None
                        else float(row["b_entropy"] - row["a_entropy"])
                    )
                    vals = {
                        "kl_a_to_b": row.get("kl_a_to_b"),
                        "kl_b_to_a": row.get("kl_b_to_a"),
                        "js_divergence": row.get("js_divergence"),
                        "total_variation": row.get("total_variation"),
                        "a_entropy": row.get("a_entropy"),
                        "b_entropy": row.get("b_entropy"),
                        "delta_entropy": delta_h,
                    }
                    for k, v in vals.items():
                        bucket[k].append((gid, v))
                        gbucket[k].append((gid, v))

            if "triad" in analyses:
                triad_req = {
                    "prompt": item["prompt"],
                    "anchor": data["anchor"],
                    "conditions": data["conditions"],
                    "layers": data.get("layers", "all"),
                    "sites": data.get("sites", ["block"]),
                }
                triad_res = run_triad(state, triad_req)
                _track_vram(triad_res)
                p_summary["triad_points"] = len(triad_res["geometry"])
                for g_row in triad_res["geometry"]:
                    layer, site = int(g_row["layer"]), str(g_row["site"])
                    for pair in g_row["pairs"]:
                        key = (layer, site, int(pair["teacher"]), int(pair["student"]))
                        bucket = triad_samples.setdefault(key, {k: [] for k in TRIAD_METRICS})
                        for m in TRIAD_METRICS:
                            bucket[m].append((gid, pair.get(m)))

            if "sweep" in analyses:
                sweep_req = {
                    "prompt": item["prompt"],
                    "condition_a": data["condition_a"],
                    "condition_b": data["condition_b"],
                    "target_condition": data.get("target_condition", "b"),
                    "layers": data.get("layers", "all"),
                    "sites": data.get("sites", ["block"]),
                    "alpha": data.get("alpha", 1.0),
                    "cumulative": data.get("cumulative", False),
                    "max_points": data.get("max_points", MAX_SWEEP_POINTS),
                }
                sweep_res = run_sweep(state, sweep_req)
                _track_vram(sweep_res)
                p_summary["sweep_points"] = len(sweep_res["points"])
                for pt in sweep_res["points"]:
                    key = (int(pt["layer"]), str(pt["site"]))
                    bucket = sweep_samples.setdefault(key, {k: [] for k in SWEEP_METRICS})
                    for m in SWEEP_METRICS:
                        bucket[m].append((gid, pt.get(m)))

            if state.runtime.model is not None and count_forward_hooks(state.runtime.model) != 0:
                hooks_verified_zero = False
                raise RuntimeError("forward hook leaked during batch observatory cycle")
            prompt_summaries.append(p_summary)
    finally:
        state.comparison = prior_comparison

    elapsed_total = time.monotonic() - started
    groups_evaluated = sorted({p["group_id"] for p in prompt_summaries})

    report = {
        "schema_version": SCHEMA_VERSION,
        "label": str(data.get("label") or "Batch Observatory Run")[:160],
        "analyses": list(analyses),
        "caps": {
            "max_prompts": max_prompts,
            "max_runtime_seconds": max_runtime_seconds,
            "runtime_cap_check": "between_prompts_cooperative_no_forward_interrupt",
            "max_bootstrap_resamples": MAX_BOOTSTRAP_RESAMPLES,
            "vram_limit_bytes": getattr(state.runtime, "_vram_limit", None),
        },
        "execution": {
            "requested_prompts": len(prompts),
            "completed_prompts": len(prompt_summaries),
            "distinct_groups": len(groups_evaluated),
            "groups": groups_evaluated,
            "elapsed_seconds": elapsed_total,
            "stopped_early": stopped_early_reason is not None,
            "stopped_early_reason": stopped_early_reason,
            "max_vram_bytes": max_vram_observed,
            "hooks_verified_zero": hooks_verified_zero,
            "seed": seed,
            "confidence_level": confidence_level,
            "bootstrap_resamples": bootstrap_resamples,
        },
        "prompts": prompt_summaries,
        "diff_lens": None,
        "triad": None,
        "sweep": None,
        "note": (
            "Aggregates are computed in float64 across completed prompts. Undefined / zero-denominator "
            "values (null) are excluded from medians/IQRs/CIs and counted explicitly in null_count; "
            "they are never coerced to 0. CIs resample whole groups and recompute the pooled-prompt median. "
            "Runtime cap is cooperative, checked between prompts; a prompt's analyses can exceed it."
        ),
    }

    if "diff_lens" in analyses:
        layer_rows = []
        for idx_l, layer in enumerate(sorted(dl_samples)):
            metrics = {
                m: summarize_values(
                    dl_samples[layer][m],
                    bootstrap_resamples=bootstrap_resamples,
                    confidence_level=confidence_level,
                    seed=seed + 1009 * idx_l + idx_m,
                )
                for idx_m, m in enumerate(DIFF_LENS_METRICS)
            }
            layer_rows.append({"layer": layer, "metrics": metrics})
        by_group = {}
        for grp in sorted(dl_group_samples):
            by_group[grp] = [
                {
                    "layer": layer,
                    "metrics": {
                        m: summarize_values(
                            dl_group_samples[grp][layer][m],
                            bootstrap_resamples=0,
                            confidence_level=confidence_level,
                            seed=seed,
                        )
                        for m in DIFF_LENS_METRICS
                    },
                }
                for layer in sorted(dl_group_samples[grp])
            ]
        report["diff_lens"] = {"layers": layer_rows, "by_group": by_group}

    if "triad" in analyses:
        geom_rows = []
        for idx_k, (layer, site, teacher, student) in enumerate(sorted(triad_samples)):
            metrics = {
                m: summarize_values(
                    triad_samples[(layer, site, teacher, student)][m],
                    bootstrap_resamples=bootstrap_resamples,
                    confidence_level=confidence_level,
                    seed=seed + 2017 * idx_k + idx_m,
                )
                for idx_m, m in enumerate(TRIAD_METRICS)
            }
            geom_rows.append({
                "layer": layer,
                "site": site,
                "teacher": teacher,
                "student": student,
                "metrics": metrics,
            })
        report["triad"] = {"geometry": geom_rows}

    if "sweep" in analyses:
        pt_rows = []
        for idx_k, (layer, site) in enumerate(sorted(sweep_samples)):
            metrics = {
                m: summarize_values(
                    sweep_samples[(layer, site)][m],
                    bootstrap_resamples=bootstrap_resamples,
                    confidence_level=confidence_level,
                    seed=seed + 3037 * idx_k + idx_m,
                )
                for idx_m, m in enumerate(SWEEP_METRICS)
            }
            pt_rows.append({"layer": layer, "site": site, "metrics": metrics})
        report["sweep"] = {"points": pt_rows}

    report["csv"] = batch_to_csv(report)
    return report
