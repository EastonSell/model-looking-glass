/* Phase 2 Latent Distillation Observatory UI:
 *  1. Differential Logit Lens & Direct Logit Attribution (POST /api/compare/lens)
 *  2. Automated Causal Patching Sweep (POST /api/compare/sweep)
 *  3. LoRA Weight-Space Spectral & Subspace X-Ray (POST /api/adapters/analyze)
 *  4. Latent Distillation Triad & 2D/3D SVD Trajectory (POST /api/compare/triad)
 *
 * Talks exclusively to the local loopback API via ctx.api (X-MLG-Token).
 * Strictly preserves QA contract #61 & #85 semantics:
 *  - Null ratios render as "—", never coerced to 0.
 *  - Un-clipped negative restoration and >100% overshoot are preserved visually and numerically.
 *  - DLA explicitly notes nonlinear final_norm (raw_unembed_projection).
 *  - frobenius_cosine is strictly labeled Weight-Update Alignment; subspace overlaps show chance levels.
 *  - orthogonal_drift_frac is strictly labeled Residual Orthogonal to Teacher Drift.
 *  - Last-layer block patch at the last token is explicitly marked as 100% by construction.
 */
(function (global) {
  'use strict';

  const SVG_NS = 'http://www.w3.org/2000/svg';
  const PROJ_ORDER = ['q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj', 'c_attn', 'c_proj', 'c_fc'];
  const PALETTE = ['#2a78d6', '#eb6834', '#1baf7a', '#8c54d0', '#d48d00', '#c93b6b', '#0f8c8c'];
  const MAX_SWEEP_POINTS = 48;

  function batchRows(res) {
    const rows = [];
    for (const r of res.diff_lens?.layers || []) rows.push({analysis:'diff_lens', layer:r.layer, tag:'block', metrics:r.metrics});
    for (const [group, entries] of Object.entries(res.diff_lens?.by_group || {})) {
      for (const r of entries) rows.push({analysis:'diff_lens', group, layer:r.layer, tag:`block · group: ${group}`, metrics:r.metrics});
    }
    for (const r of res.triad?.geometry || []) rows.push({analysis:'triad', layer:r.layer, tag:`${r.site} (${r.teacher}→${r.student})`, metrics:r.metrics});
    for (const r of res.sweep?.points || []) rows.push({analysis:'sweep', layer:r.layer, tag:r.site, metrics:r.metrics});
    return rows;
  }

  function batchSeries(rows, analysis, metric) {
    const groups = new Map();
    for (const row of rows) {
      if (row.group !== undefined || row.analysis !== analysis || row.metrics?.[metric]?.median == null) continue;
      if (!groups.has(row.tag)) groups.set(row.tag, []);
      groups.get(row.tag).push(row);
    }
    return Array.from(groups, ([label, points]) => ({label, points:points.sort((a,b)=>a.layer-b.layer)}));
  }

  function svgEl(tag, attrs) {
    const node = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) node.setAttribute(k, String(v));
    }
    return node;
  }

  function hexToRgb(hex) {
    return [
      parseInt(hex.slice(1, 3), 16),
      parseInt(hex.slice(3, 5), 16),
      parseInt(hex.slice(5, 7), 16),
    ];
  }

  function lerpHex(aHex, bHex, t) {
    const c = Math.min(1, Math.max(0, Number.isFinite(t) ? t : 0));
    const a = hexToRgb(aHex);
    const b = hexToRgb(bHex);
    const r = Math.round(a[0] + (b[0] - a[0]) * c);
    const g = Math.round(a[1] + (b[1] - a[1]) * c);
    const bl = Math.round(a[2] + (b[2] - a[2]) * c);
    return `#${[r, g, bl].map((x) => x.toString(16).padStart(2, '0')).join('')}`;
  }

  /* Diverging color for Weight-Update Alignment (-1 orange -> 0 neutral grey -> +1 blue). */
  function alignmentColor(cos) {
    if (typeof cos !== 'number' || !Number.isFinite(cos)) return '#ecebe6';
    const clamped = Math.max(-1, Math.min(1, cos));
    if (clamped >= 0) return lerpHex('#e6e4dc', '#1c5cab', Math.pow(clamped, 0.78));
    return lerpHex('#e6e4dc', '#d4521e', Math.pow(-clamped, 0.78));
  }

  /* Diverging color for un-clipped Causal Restoration %:
   *  < 0%     : orange/red (patch worsened divergence)
   *  0%       : neutral paper grey
   *  0..100%  : teal/green (restoration toward donor)
   *  > 100%   : deep cobalt blue (overshoot past donor)
   */
  function restorationColor(pct, maxAbsNeg = 100) {
    if (typeof pct !== 'number' || !Number.isFinite(pct)) return '#ecebe6';
    if (pct < 0) {
      const denom = Math.max(25, maxAbsNeg);
      return lerpHex('#efe7e0', '#d63f2e', Math.min(1, Math.abs(pct) / denom));
    }
    if (pct <= 100) {
      return lerpHex('#e8ece8', '#158a60', Math.min(1, pct / 100));
    }
    return lerpHex('#158a60', '#1c5cab', Math.min(1, (pct - 100) / 100));
  }

  function downloadJson(obj, filename) {
    const blob = new Blob([JSON.stringify(obj, null, 2)], { type: 'application/json' });
    const url = URL.createObjectURL(blob);
    const link = document.createElement('a');
    link.href = url;
    link.download = filename;
    link.click();
    setTimeout(() => URL.revokeObjectURL(url), 1000);
  }

  function parseLayersInput(raw) {
    const text = String(raw || '').trim();
    if (!text || text.toLowerCase() === 'all') return 'all';
    const parts = text.split(',').map((s) => s.trim()).filter(Boolean);
    if (!parts.length || parts.some((s) => !/^\d+$/.test(s))) {
      throw new Error('Layers must be "all" or comma-separated non-negative integers (e.g. 0, 4, 8).');
    }
    return Array.from(new Set(parts.map(Number))).sort((a, b) => a - b);
  }

  function parseOptionalIndex(raw, name) {
    const text = String(raw ?? '').trim();
    if (!text) return undefined;
    if (!/^\d+$/.test(text)) throw new Error(`${name} must be a non-negative integer.`);
    const val = Number(text);
    if (!Number.isSafeInteger(val) || val < 0) throw new Error(`${name} must be a non-negative integer.`);
    return val;
  }

  function create(ctx) {
    const $ = (id) => document.getElementById(id);
    const { el, cell, fmtNum, fmtSigned, fmtPct, fmtBytes, visibleToken, rampColor, inkOn, setBanner } = ctx.helpers;

    const dState = {
      busy: false,
      // 1. Diff Logit Lens
      lensResult: null,
      lensCurveMode: 'div', // 'div' | 'ent'
      lensPinAxis: 'prob', // 'prob' | 'rank'
      lensSelectedLayer: null,
      pinnedTokens: [], // [{token_id, text}]
      resolvedSuggestions: [],
      // 2. Causal Sweep
      sweepResult: null,
      sweepMetric: 'js_restoration_pct',
      // 3. Spectral X-Ray
      spectralResult: null,
      spectralMetric: 'frobenius_norm',
      spectralSelectedPath: null,
      // 4. Triad & 3D Trajectory
      triadResult: null,
      triadConditions: [], // [{kind, adapter_id, scale, rank_slice}]
      triadSource: 'drift', // 'drift' | 'hidden'
      triadRenderMode: '3d', // '3d' | '2d'
      triadPlane: 'xy',
      triadPairKey: '',
      triadThree: null,
      // 5. Multi-Adapter Superposition (#34)
      superposResult: null,
      superposTerms: [], // [{adapter_id, scale, rank_slice}]
    };

    function syncBusy() {
      const dis = dState.busy;
      const setDis = (id, flag) => { const n = $(id); if (n) n.disabled = !!flag; };
      const cmp = ctx.getState().compareResult;
      const adapters = ctx.getState().adaptersState.adapters || [];

      setDis('dlens-run-btn', dis || !cmp?.compare_id);
      setDis('dlens-pin-add', dis || !cmp?.compare_id);
      setDis('dlens-export-btn', dis || !dState.lensResult);

      setDis('sweep-run-btn', dis);
      setDis('sweep-run-all-btn', dis);
      setDis('sweep-export-btn', dis || !dState.sweepResult);

      setDis('spectral-run-btn', dis || !adapters.length);
      setDis('spectral-export-btn', dis || !dState.spectralResult);
      setDis('spectral-ablate-apply', dis || !adapters.length);
      setDis('spectral-ablate-run', dis || !adapters.length);

      setDis('triad-run-btn', dis);
      setDis('triad-add-cond', dis || dState.triadConditions.length >= 7);
      setDis('triad-export-btn', dis || !dState.triadResult);

      setDis('superpos-run-btn', dis || !adapters.length);
      setDis('superpos-add-term', dis || !adapters.length || dState.superposTerms.length >= 8);
      setDis('superpos-export-btn', dis || !dState.superposResult);

      setDis('batch-run-btn', dis);
      setDis('batch-export-json', dis || !dState.batchResult);
      setDis('batch-export-csv', dis || !dState.batchResult?.csv);
    }

    function appendControlsPills(bar, controls, vramBytes) {
      if (!bar) return;
      const c = controls || {};
      if (c.hooks_remaining_before !== undefined || c.hooks_remaining_after !== undefined) {
        const ok = c.hooks_remaining_before === 0 && c.hooks_remaining_after === 0;
        bar.append(el('span', `mlg-pill ${ok ? 'ok' : 'err'}`,
          ok ? 'Hooks: 0 / 0' : `HOOK LEAK: ${c.hooks_remaining_before ?? '?'} → ${c.hooks_remaining_after ?? '?'}`));
      }
      if (c.base_weights_unchanged !== undefined) {
        bar.append(el('span', `mlg-pill ${c.base_weights_unchanged ? 'ok' : 'err'}`,
          c.base_weights_unchanged ? 'Base weights unchanged' : 'BASE WEIGHTS MUTATED'));
      }
      if (Number.isFinite(c.null_edit_max_abs_logit_delta)) {
        const ok = c.null_edit_max_abs_logit_delta === 0;
        bar.append(el('span', `mlg-pill ${ok ? 'ok' : 'warn'}`, `Null edit |Δ|: ${fmtNum(c.null_edit_max_abs_logit_delta, 4)}`));
      }
      if (Number.isFinite(c.restored_max_abs_logit_delta)) {
        const ok = c.restored_max_abs_logit_delta === 0;
        bar.append(el('span', `mlg-pill ${ok ? 'ok' : 'err'}`, `Restored |Δ|: ${fmtNum(c.restored_max_abs_logit_delta, 4)}`));
      }
      if (Number.isFinite(vramBytes) && vramBytes > 0) {
        bar.append(el('span', 'mlg-pill', `VRAM: ${fmtBytes(vramBytes)}`));
      }
    }

    /* ====================================================================
       1. DIFFERENTIAL LOGIT LENS & DIRECT LOGIT ATTRIBUTION
       ==================================================================== */

    function syncLensPositionsFromCompare() {
      const cmp = ctx.getState().compareResult;
      const sel = $('dlens-position');
      if (!sel) return;
      const prev = sel.value;
      sel.replaceChildren();
      const tokens = Array.isArray(cmp?.tokens) ? cmp.tokens : [];
      if (!tokens.length) {
        const opt = document.createElement('option');
        opt.value = '';
        opt.textContent = 'Run a comparison first (with block captured)';
        sel.append(opt);
        return;
      }
      tokens.forEach((tok, idx) => {
        const opt = document.createElement('option');
        opt.value = String(tok.position);
        const suffix = idx === tokens.length - 1 ? ' (last)' : '';
        opt.textContent = `p${tok.position}: ${visibleToken(tok.text)} · #${tok.token_id ?? '?'}${suffix}`;
        sel.append(opt);
      });
      if (prev && tokens.some((t) => String(t.position) === prev)) {
        sel.value = prev;
      } else {
        sel.value = String(tokens[tokens.length - 1].position);
      }
    }

    function renderPinnedChips() {
      const bar = $('dlens-pin-chips');
      if (!bar) return;
      bar.replaceChildren();
      if (!dState.pinnedTokens.length && !dState.resolvedSuggestions.length) {
        bar.append(el('span', 'hint', 'No pinned tokens yet. Type a word above or click "Pin" on any promoted/suppressed token below.'));
        return;
      }
      for (const tok of dState.pinnedTokens) {
        const chip = el('span', 'obs-pin-chip');
        chip.append(el('span', '', `${visibleToken(tok.text)} #${tok.token_id}`));
        const rm = el('button', 'quiet', '×');
        rm.type = 'button';
        rm.setAttribute('aria-label', `Unpin ${tok.text}`);
        rm.addEventListener('click', () => {
          dState.pinnedTokens = dState.pinnedTokens.filter((p) => p.token_id !== tok.token_id);
          renderPinnedChips();
          if (dState.lensResult) runDiffLens();
        });
        chip.append(rm);
        bar.append(chip);
      }
      if (dState.resolvedSuggestions.length) {
        bar.append(el('span', 'hint', 'Alternate tokenizations:'));
        for (const cand of dState.resolvedSuggestions) {
          if (dState.pinnedTokens.some((p) => p.token_id === cand.token_id)) continue;
          const btn = el('button', 'compare-recipe-btn', `+ ${visibleToken(cand.text)} #${cand.token_id}`);
          btn.type = 'button';
          btn.title = `Typed "${cand.typed}" (${cand.single_token ? 'single token' : `${cand.token_count} tokens, first token`})`;
          btn.addEventListener('click', () => addPinnedToken(cand.token_id, cand.text));
          bar.append(btn);
        }
      }
    }

    function addPinnedToken(tokenId, text) {
      if (!Number.isSafeInteger(tokenId)) return;
      if (dState.pinnedTokens.some((p) => p.token_id === tokenId)) return;
      if (dState.pinnedTokens.length >= 8) {
        setBanner('dlens-status', 'Maximum of 8 pinned tokens reached. Remove one before pinning another.', true);
        return;
      }
      dState.pinnedTokens.push({ token_id: tokenId, text: text ?? `#${tokenId}` });
      dState.resolvedSuggestions = dState.resolvedSuggestions.filter((c) => c.token_id !== tokenId);
      renderPinnedChips();
      runDiffLens();
    }

    async function runDiffLens(resolveText = null) {
      const cmp = ctx.getState().compareResult;
      if (!cmp?.compare_id) {
        setBanner('dlens-status', 'Run a Side-by-Side Comparison (including the block site) before running Differential Logit Lens.', true);
        return;
      }
      const sites = Array.isArray(cmp.sites) ? cmp.sites : [];
      if (sites.length && !sites.includes('block')) {
        setBanner('dlens-status', 'The active comparison did not capture the "block" site. Re-run Side-by-Side Diff with "block" checked.', true);
        return;
      }

      const posRaw = $('dlens-position')?.value;
      const topK = Number($('dlens-topk')?.value || 5);
      if (!Number.isSafeInteger(topK) || topK < 1 || topK > 10) {
        setBanner('dlens-status', 'Top-K must be an integer between 1 and 10.', true);
        return;
      }
      const body = {
        compare_id: cmp.compare_id,
        top_k: topK,
        pinned_token_ids: dState.pinnedTokens.map((p) => p.token_id),
      };
      if (posRaw !== undefined && posRaw !== '') body.position = Number(posRaw);
      if (resolveText) body.resolve_text = resolveText;

      setBanner('dlens-status', 'Decoding captured layers through final_norm + lm_head (0 extra forwards)…');
      try {
        await ctx.runExclusive('Running Differential Logit Lens & DLA…', async () => {
          const res = await ctx.api('compare/lens', body);
          let unresolvedMsg = '';
          // If the user typed text to pin, auto-pin the best resolved token and re-fetch its trajectory.
          if (resolveText && Array.isArray(res.resolved) && res.resolved.length) {
            const best = res.resolved.find((c) => c.single_token && c.typed.startsWith(' '))
              || res.resolved.find((c) => c.single_token)
              || res.resolved[0];
            dState.resolvedSuggestions = res.resolved.filter((c) => c.token_id !== best.token_id);
            if (!dState.pinnedTokens.some((p) => p.token_id === best.token_id) && dState.pinnedTokens.length < 8) {
              dState.pinnedTokens.push({ token_id: best.token_id, text: best.text });
              const follow = await ctx.api('compare/lens', {
                compare_id: cmp.compare_id,
                position: body.position,
                top_k: topK,
                pinned_token_ids: dState.pinnedTokens.map((p) => p.token_id),
              });
              dState.lensResult = follow;
            } else {
              dState.lensResult = res;
            }
            if ($('dlens-pin-input')) $('dlens-pin-input').value = '';
          } else {
            if (resolveText) {
              unresolvedMsg = `Could not resolve "${resolveText}" to a vocabulary token.`;
            }
            dState.lensResult = res;
          }
          if (Array.isArray(dState.lensResult?.pinned)) {
            dState.pinnedTokens = dState.lensResult.pinned.map((p) => ({ token_id: p.token_id, text: p.text }));
          }
          const rows = Array.isArray(dState.lensResult?.layers) ? dState.lensResult.layers : [];
          if (rows.length && !rows.some((r) => r.layer === dState.lensSelectedLayer)) {
            dState.lensSelectedLayer = rows[rows.length - 1].layer;
          }
          setBanner('dlens-status', unresolvedMsg, !!unresolvedMsg);
          renderPinnedChips();
          renderDiffLens();
        });
      } catch (err) {
        setBanner('dlens-status', `Differential Logit Lens failed: ${err.message || err}`, true);
      } finally {
        syncBusy();
      }
    }

    function renderDiffLens() {
      const res = dState.lensResult;
      const box = $('dlens-results');
      if (!box) return;
      if (!res || !Array.isArray(res.layers) || !res.layers.length) {
        box.hidden = true;
        return;
      }
      box.hidden = false;

      // Meta & consistency bar
      const metaBar = $('dlens-meta-bar');
      if (metaBar) {
        metaBar.replaceChildren();
        const cmp = ctx.getState().compareResult;
        metaBar.append(el('span', 'mlg-pill cond-a', `A: ${ctx.conditionSummaryLabel(cmp?.condition_a, 'A')}`));
        metaBar.append(el('span', 'mlg-pill cond-b', `B: ${ctx.conditionSummaryLabel(cmp?.condition_b, 'B')}`));
        metaBar.append(el('span', 'mlg-pill', `pos: p${res.position}`));
        if (res.decoder) metaBar.append(el('span', 'mlg-pill', `decoder: ${res.decoder}`));
        if (res.dla_mode) metaBar.append(el('span', 'mlg-pill accent', `DLA: ${res.dla_mode}`));
        if (res.consistency) {
          const aErr = res.consistency.a_max_abs_logit_delta;
          const bErr = res.consistency.b_max_abs_logit_delta;
          const ok = Number.isFinite(aErr) && Number.isFinite(bErr) && Math.max(aErr, bErr) < 1e-3;
          metaBar.append(el('span', `mlg-pill ${ok ? 'ok' : 'warn'}`,
            `Last-layer parity |Δlogit|: A=${fmtNum(aErr, 3)}, B=${fmtNum(bErr, 3)}`));
        }
      }

      // Explicit normalization & lens scope caveat
      const caveat = $('dlens-caveat');
      if (caveat) {
        caveat.replaceChildren();
        caveat.append(
          el('strong', '', `Scope & Normalization (${res.dla_mode || 'raw_unembed_projection'}): `),
          document.createTextNode(res.dla_normalization_note || 'Attention + MLP DLA uses raw unembedding projection (Δh @ W_U) and skips nonlinear final_norm, so it is not an exact additive causal decomposition of normalized logits.'),
        );
        if (res.note) {
          caveat.append(el('div', 'hint', res.note));
        }
      }

      // Layer selector sync
      const layerSel = $('dlens-layer-select');
      if (layerSel) {
        layerSel.replaceChildren();
        for (const row of res.layers) {
          const opt = document.createElement('option');
          opt.value = String(row.layer);
          opt.textContent = `Layer ${row.layer} (JS=${fmtNum(row.js_divergence, 3)})`;
          layerSel.append(opt);
        }
        layerSel.value = String(dState.lensSelectedLayer ?? res.layers[res.layers.length - 1].layer);
      }

      renderDiffLensCurve(res);
      renderPinnedTrajectories(res);
      renderDiffLensLayerDetail(res);
      syncBusy();
    }

    function renderDiffLensCurve(res) {
      const legend = $('dlens-curve-legend');
      const box = $('dlens-curve-svg');
      if (!box) return;
      box.replaceChildren();
      if (legend) legend.replaceChildren();

      const rows = res.layers;
      const isEnt = dState.lensCurveMode === 'ent';
      const series = isEnt
        ? [
          { key: 'a_entropy', label: 'Condition A Entropy (nats)', color: '#2a78d6' },
          { key: 'b_entropy', label: 'Condition B Entropy (nats)', color: '#eb6834' },
        ]
        : [
          { key: 'kl_a_to_b', label: 'KL(A ‖ B)', color: '#2a78d6' },
          { key: 'kl_b_to_a', label: 'KL(B ‖ A)', color: '#eb6834' },
          { key: 'js_divergence', label: 'JS Divergence', color: '#1baf7a' },
          { key: 'total_variation', label: 'Total Variation', color: '#1a1a19' },
        ];

      let maxVal = 0;
      for (const row of rows) {
        for (const s of series) {
          const v = Number(row[s.key]);
          if (Number.isFinite(v) && v > maxVal) maxVal = v;
        }
      }
      if (maxVal <= 0) maxVal = 1;

      if (legend) {
        for (const s of series) {
          const item = el('span', 'compare-curve-key');
          const sw = el('span', 'compare-curve-swatch');
          sw.style.background = s.color;
          item.append(sw, document.createTextNode(s.label));
          legend.append(item);
        }
      }

      const W = 740;
      const H = 220;
      const pad = { top: 18, right: 20, bottom: 32, left: 56 };
      const plotW = W - pad.left - pad.right;
      const plotH = H - pad.top - pad.bottom;
      const xFor = (idx) => (rows.length <= 1 ? pad.left + plotW / 2 : pad.left + (idx / (rows.length - 1)) * plotW);
      const yFor = (val) => pad.top + plotH - (Math.max(0, val) / maxVal) * plotH;

      const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': isEnt ? 'Layer entropy curves' : 'Differential logit lens divergence curves' });

      for (let i = 0; i <= 4; i++) {
        const frac = i / 4;
        const y = pad.top + plotH * (1 - frac);
        svg.append(svgEl('line', { x1: pad.left, y1: y, x2: W - pad.right, y2: y, stroke: '#e2e0d8', 'stroke-width': 1, 'stroke-dasharray': i === 0 ? '' : '3 3' }));
        const t = svgEl('text', { x: pad.left - 8, y: y + 3.5, 'text-anchor': 'end', fill: '#6b6a66', 'font-size': 10, 'font-family': 'var(--mono)' });
        t.textContent = fmtNum(maxVal * frac, 3);
        svg.append(t);
      }

      const selIdx = rows.findIndex((r) => r.layer === dState.lensSelectedLayer);
      if (selIdx >= 0) {
        const sx = xFor(selIdx);
        svg.append(svgEl('line', { x1: sx, y1: pad.top, x2: sx, y2: H - pad.bottom, stroke: '#1a1a19', 'stroke-width': 1.2, 'stroke-dasharray': '4 3', opacity: 0.55 }));
      }

      const step = Math.max(1, Math.ceil(rows.length / 12));
      rows.forEach((row, idx) => {
        if (idx % step === 0 || idx === rows.length - 1) {
          const tx = svgEl('text', { x: xFor(idx), y: H - 10, 'text-anchor': 'middle', fill: '#6b6a66', 'font-size': 10, 'font-family': 'var(--mono)' });
          tx.textContent = `L${row.layer}`;
          svg.append(tx);
        }
      });

      for (const s of series) {
        const pts = [];
        rows.forEach((row, idx) => {
          const v = Number(row[s.key]);
          if (Number.isFinite(v)) pts.push({ layer: row.layer, x: xFor(idx), y: yFor(v), val: v, row });
        });
        if (pts.length > 1) {
          svg.append(svgEl('polyline', {
            fill: 'none', stroke: s.color, 'stroke-width': 2, 'stroke-linejoin': 'round', 'stroke-linecap': 'round',
            points: pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' '),
          }));
        }
        for (const p of pts) {
          const isSel = p.layer === dState.lensSelectedLayer;
          const circle = svgEl('circle', {
            cx: p.x.toFixed(1), cy: p.y.toFixed(1),
            r: isSel ? 5.2 : 3.2, fill: isSel ? '#ffffff' : s.color,
            stroke: s.color, 'stroke-width': isSel ? 2.4 : 1, class: 'compare-curve-node',
          });
          const title = svgEl('title', {});
          title.textContent = `Layer ${p.layer} · ${s.label}: ${fmtNum(p.val, 5)}\nJS=${fmtNum(p.row.js_divergence, 4)} · TV=${fmtNum(p.row.total_variation, 4)}`;
          circle.append(title);
          circle.addEventListener('click', () => {
            dState.lensSelectedLayer = p.layer;
            if ($('dlens-layer-select')) $('dlens-layer-select').value = String(p.layer);
            renderDiffLensCurve(res);
            renderDiffLensLayerDetail(res);
          });
          svg.append(circle);
        }
      }
      box.append(svg);
    }

    function renderPinnedTrajectories(res) {
      const card = $('dlens-pinned-card');
      const legend = $('dlens-pinned-legend');
      const box = $('dlens-pinned-svg');
      const thead = $('dlens-pinned-thead');
      const tbody = $('dlens-pinned-tbody');
      if (!card || !box) return;

      const pinned = Array.isArray(res.pinned) ? res.pinned : [];
      if (!pinned.length) {
        card.hidden = true;
        return;
      }
      card.hidden = false;
      box.replaceChildren();
      if (legend) legend.replaceChildren();

      const rows = res.layers;
      const isRank = dState.lensPinAxis === 'rank';

      if (legend) {
        pinned.forEach((p, idx) => {
          const item = el('span', 'compare-curve-key');
          const sw = el('span', 'compare-curve-swatch');
          sw.style.background = PALETTE[idx % PALETTE.length];
          item.append(sw, document.createTextNode(`${visibleToken(p.text)} #${p.token_id}`));
          legend.append(item);
        });
        legend.append(el('span', 'hint', 'Solid line = Condition A · Dashed line = Condition B'));
      }

      let maxProb = 0.05;
      let maxRank = 10;
      for (const row of rows) {
        for (const item of row.pinned || []) {
          if (Number.isFinite(item.a_prob)) maxProb = Math.max(maxProb, item.a_prob);
          if (Number.isFinite(item.b_prob)) maxProb = Math.max(maxProb, item.b_prob);
          if (Number.isFinite(item.a_rank)) maxRank = Math.max(maxRank, item.a_rank);
          if (Number.isFinite(item.b_rank)) maxRank = Math.max(maxRank, item.b_rank);
        }
      }
      const logMaxRank = Math.log10(Math.max(10, maxRank));

      const W = 740;
      const H = 210;
      const pad = { top: 18, right: 20, bottom: 30, left: 56 };
      const plotW = W - pad.left - pad.right;
      const plotH = H - pad.top - pad.bottom;
      const xFor = (idx) => (rows.length <= 1 ? pad.left + plotW / 2 : pad.left + (idx / (rows.length - 1)) * plotW);
      const yForProb = (prob) => pad.top + plotH - (Math.max(0, prob) / maxProb) * plotH;
      const yForRank = (rank) => pad.top + (Math.log10(Math.max(1, rank)) / logMaxRank) * plotH;

      const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Pinned token dual trajectories (A vs B)' });

      if (isRank) {
        const ticks = [1, 10, 100, 1000, 10000].filter((r) => r <= Math.max(10, maxRank * 1.2));
        for (const r of ticks) {
          const y = yForRank(r);
          svg.append(svgEl('line', { x1: pad.left, y1: y, x2: W - pad.right, y2: y, stroke: '#e2e0d8', 'stroke-width': 1, 'stroke-dasharray': r === 1 ? '' : '3 3' }));
          const t = svgEl('text', { x: pad.left - 8, y: y + 3.5, 'text-anchor': 'end', fill: '#6b6a66', 'font-size': 10, 'font-family': 'var(--mono)' });
          t.textContent = `#${r}`;
          svg.append(t);
        }
      } else {
        for (let i = 0; i <= 4; i++) {
          const frac = i / 4;
          const y = pad.top + plotH * (1 - frac);
          svg.append(svgEl('line', { x1: pad.left, y1: y, x2: W - pad.right, y2: y, stroke: '#e2e0d8', 'stroke-width': 1, 'stroke-dasharray': i === 0 ? '' : '3 3' }));
          const t = svgEl('text', { x: pad.left - 8, y: y + 3.5, 'text-anchor': 'end', fill: '#6b6a66', 'font-size': 10, 'font-family': 'var(--mono)' });
          t.textContent = `${(maxProb * frac * 100).toFixed(1)}%`;
          svg.append(t);
        }
      }

      const step = Math.max(1, Math.ceil(rows.length / 12));
      rows.forEach((row, idx) => {
        if (idx % step === 0 || idx === rows.length - 1) {
          const tx = svgEl('text', { x: xFor(idx), y: H - 8, 'text-anchor': 'middle', fill: '#6b6a66', 'font-size': 10, 'font-family': 'var(--mono)' });
          tx.textContent = `L${row.layer}`;
          svg.append(tx);
        }
      });

      pinned.forEach((tok, pIdx) => {
        const color = PALETTE[pIdx % PALETTE.length];
        for (const side of ['a', 'b']) {
          const pts = [];
          rows.forEach((row, idx) => {
            const match = (row.pinned || []).find((x) => x.token_id === tok.token_id);
            if (!match) return;
            const raw = isRank ? match[`${side}_rank`] : match[`${side}_prob`];
            if (Number.isFinite(raw)) {
              pts.push({ layer: row.layer, x: xFor(idx), y: isRank ? yForRank(raw) : yForProb(raw), match });
            }
          });
          if (pts.length > 1) {
            svg.append(svgEl('polyline', {
              fill: 'none', stroke: color, 'stroke-width': 2,
              'stroke-dasharray': side === 'b' ? '5 3' : '',
              points: pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' '),
            }));
          }
          for (const p of pts) {
            const c = svgEl('circle', { cx: p.x.toFixed(1), cy: p.y.toFixed(1), r: 3, fill: side === 'a' ? color : '#ffffff', stroke: color, 'stroke-width': 1.5 });
            const title = svgEl('title', {});
            title.textContent = `${visibleToken(tok.text)} · Layer ${p.layer} (${side.toUpperCase()})\nProb: ${fmtPct(p.match[`${side}_prob`])} · Rank: #${p.match[`${side}_rank`]} · Δlogit: ${fmtSigned(p.match.delta_logit, 3)}`;
            c.append(title);
            svg.append(c);
          }
        }
      });
      box.append(svg);

      if (thead && tbody) {
        thead.replaceChildren();
        tbody.replaceChildren();
        const htr = document.createElement('tr');
        htr.append(el('th', '', 'Layer'));
        for (const tok of pinned) {
          htr.append(el('th', '', `${visibleToken(tok.text)} A% / B% (Rank A→B)`));
        }
        thead.append(htr);
        for (const row of rows) {
          const tr = document.createElement('tr');
          cell(tr, `L${row.layer}`);
          for (const tok of pinned) {
            const m = (row.pinned || []).find((x) => x.token_id === tok.token_id);
            cell(tr, m ? `${fmtPct(m.a_prob)} / ${fmtPct(m.b_prob)} (#${m.a_rank}→#${m.b_rank})` : '—');
          }
          tbody.append(tr);
        }
      }
    }

    function renderDiffLensLayerDetail(res) {
      const row = res.layers.find((r) => r.layer === dState.lensSelectedLayer) || res.layers[res.layers.length - 1];
      if (!row) return;

      // DLA breakdown
      const dlaBars = $('dlens-dla-bars');
      const dlaTbody = $('dlens-dla-tbody');
      const dlaSub = $('dlens-dla-sub');
      if (dlaSub) {
        dlaSub.textContent = `Layer ${row.layer} · Mode: ${res.dla_mode || 'raw_unembed_projection'} (Δh @ W_U, skips nonlinear final_norm; not an exact additive causal decomposition).`;
      }
      if (dlaBars) {
        dlaBars.replaceChildren();
        const dlaRows = Array.isArray(row.dla) ? row.dla : null;
        if (!dlaRows || !dlaRows.length) {
          dlaBars.append(el('p', 'hint', 'No Attention / MLP DLA captured for this comparison. Include attention and/or mlp sites in Side-by-Side Diff to enable component DLA.'));
        } else {
          const ranked = [...dlaRows].sort((a, b) => {
            const sa = Math.abs(a.attention ?? 0) + Math.abs(a.mlp ?? 0);
            const sb = Math.abs(b.attention ?? 0) + Math.abs(b.mlp ?? 0);
            return sb - sa;
          });
          let maxAbs = 0;
          for (const item of ranked.slice(0, 12)) {
            if (Number.isFinite(item.attention)) maxAbs = Math.max(maxAbs, Math.abs(item.attention));
            if (Number.isFinite(item.mlp)) maxAbs = Math.max(maxAbs, Math.abs(item.mlp));
          }
          if (maxAbs <= 0) maxAbs = 1;

          const head = el('div', 'obs-dla-legend');
          head.append(
            el('span', 'mlg-pill cond-a', 'Attention DLA (raw Δh_attn @ W_U)'),
            el('span', 'mlg-pill cond-b', 'MLP DLA (raw Δh_mlp @ W_U)'),
          );
          dlaBars.append(head);

          for (const item of ranked.slice(0, 12)) {
            const group = el('div', 'obs-dla-row');
            const tokLabel = el('span', 'obs-dla-tok', `${visibleToken(item.text)}`);
            tokLabel.title = `${visibleToken(item.text)} · #${item.token_id}\nAttention DLA: ${fmtSigned(item.attention, 4)}\nMLP DLA: ${fmtSigned(item.mlp, 4)}`;
            const tracks = el('div', 'obs-dla-tracks');
            for (const [siteKey, cls] of [['attention', 'attn'], ['mlp', 'mlp']]) {
              const v = item[siteKey];
              const line = el('div', 'obs-dla-bar-row');
              const left = el('div', 'compare-tornado-side left');
              const right = el('div', 'compare-tornado-side right');
              if (typeof v === 'number' && Number.isFinite(v)) {
                const pct = Math.min(100, Math.max(2, (Math.abs(v) / maxAbs) * 100));
                const bar = el('span', `obs-dla-fill ${cls}${v < 0 ? ' neg' : ''}`);
                bar.style.width = `${pct.toFixed(1)}%`;
                (v < 0 ? left : right).append(bar);
              }
              const valSpan = el('span', 'obs-dla-val', typeof v === 'number' ? fmtSigned(v, 3) : '—');
              line.append(left, el('span', 'compare-tornado-axis'), right, valSpan);
              tracks.append(line);
            }
            group.append(tokLabel, tracks);
            dlaBars.append(group);
          }
        }
      }
      if (dlaTbody) {
        dlaTbody.replaceChildren();
        for (const item of row.dla || []) {
          const tr = document.createElement('tr');
          cell(tr, `${visibleToken(item.text)} · #${item.token_id}`);
          cell(tr, typeof item.attention === 'number' ? fmtSigned(item.attention, 4) : '—');
          cell(tr, typeof item.mlp === 'number' ? fmtSigned(item.mlp, 4) : '—');
          const sum = (typeof item.attention === 'number' && typeof item.mlp === 'number')
            ? item.attention + item.mlp : null;
          cell(tr, sum !== null ? fmtSigned(sum, 4) : '—');
          dlaTbody.append(tr);
        }
      }

      // Layer top A / top B + promoted/suppressed movers
      renderMiniTopBox('dlens-top-a', `Layer ${row.layer} · Condition A top`, row.a_top || [], false);
      renderMiniTopBox('dlens-top-b', `Layer ${row.layer} · Condition B top`, row.b_top || [], true);

      const moversBody = $('dlens-movers-tbody');
      if (moversBody) {
        moversBody.replaceChildren();
        const combined = [
          ...(row.delta_top_promoted || []).map((t) => ({ dir: '+B', ...t })),
          ...(row.delta_top_suppressed || []).map((t) => ({ dir: '−B', ...t })),
        ];
        if (!combined.length) {
          const tr = document.createElement('tr');
          const td = el('td', 'hint', 'No promoted or suppressed tokens at this layer.');
          td.colSpan = 7;
          tr.append(td);
          moversBody.append(tr);
        } else {
          for (const m of combined) {
            const tr = document.createElement('tr');
            cell(tr, m.dir, m.dir === '+B' ? 'delta-pos' : 'delta-neg');
            cell(tr, `${visibleToken(m.text)} · #${m.token_id}`);
            cell(tr, fmtPct(m.a_prob));
            cell(tr, fmtPct(m.b_prob));
            cell(tr, fmtSigned(m.delta_logit, 3), m.delta_logit > 0 ? 'delta-pos' : 'delta-neg');
            cell(tr, `#${m.a_rank} → #${m.b_rank}`);
            const actTd = document.createElement('td');
            const already = dState.pinnedTokens.some((p) => p.token_id === m.token_id);
            const pinBtn = el('button', 'quiet', already ? 'Pinned' : 'Pin');
            pinBtn.type = 'button';
            pinBtn.disabled = already || dState.pinnedTokens.length >= 8;
            pinBtn.addEventListener('click', () => addPinnedToken(m.token_id, m.text));
            actTd.append(pinBtn);
            tr.append(actTd);
            moversBody.append(tr);
          }
        }
      }
    }

    function renderMiniTopBox(id, heading, tokens, isCondB) {
      const box = $(id);
      if (!box) return;
      box.replaceChildren();
      box.className = `compare-tok-box${isCondB ? ' cond-b' : ''}`;
      box.append(el('h4', '', heading));
      if (!tokens.length) {
        box.append(el('p', 'hint', 'No tokens.'));
        return;
      }
      for (const t of tokens.slice(0, 5)) {
        const row = el('div', 'compare-tok-row');
        const label = el('span', '', `${visibleToken(t.text)} #${t.token_id}`);
        label.title = `Rank #${t.rank} · logit ${fmtNum(t.logit, 4)}`;
        const bar = el('span', 'compare-tok-bar');
        const fill = document.createElement('span');
        fill.style.width = `${Number.isFinite(t.prob) ? Math.min(100, Math.max(2, t.prob * 100)) : 0}%`;
        bar.append(fill);
        row.append(label, bar, el('span', '', fmtPct(t.prob)));
        box.append(row);
      }
    }

    /* ====================================================================
       2. AUTOMATED CAUSAL PATCHING SWEEP
       ==================================================================== */

    async function runCausalSweep(allThreeSequential = false) {
      let prompt;
      let conditionA;
      let conditionB;
      let layers;
      let tokenPosition;
      let alpha;
      let selectedSites;
      try {
        prompt = ($('compare-prompt')?.value || '').trim();
        if (!prompt) throw new Error('Enter a prompt in Side-by-Side Diff first.');
        conditionA = ctx.readCondition('a');
        conditionB = ctx.readCondition('b');
        layers = parseLayersInput($('sweep-layers')?.value);
        tokenPosition = parseOptionalIndex($('sweep-pos')?.value, 'Token position');
        alpha = Number($('sweep-alpha')?.value ?? 1.0);
        if (!Number.isFinite(alpha)) throw new Error('Patch alpha must be finite.');
        selectedSites = allThreeSequential
          ? ['attention', 'mlp', 'block']
          : Array.from(document.querySelectorAll('#sweep-sites input:checked'), (n) => n.value);
        if (!selectedSites.length) throw new Error('Select at least one site (attention, mlp, or block).');
      } catch (err) {
        setBanner('sweep-status', err.message || String(err), true);
        return;
      }

      const target = $('sweep-target')?.value || 'b';
      const cumulative = !!$('sweep-cumulative')?.checked;

      // Batch sequentially by site when requested or when multiple sites could exceed the 48-point cap
      const modelDepth = ctx.getModelDepth?.() || 0;
      const estimatedPerSite = Array.isArray(layers) ? layers.length : (modelDepth || 36);
      const shouldBatch = allThreeSequential || (selectedSites.length > 1 && estimatedPerSite * selectedSites.length > MAX_SWEEP_POINTS);
      const siteBatches = shouldBatch ? selectedSites.map((s) => [s]) : [selectedSites];

      setBanner('sweep-status', shouldBatch
        ? `Running sequential causal sweep across ${selectedSites.join(', ')} (1 request per site)…`
        : `Running causal patching sweep (${selectedSites.join(', ')})…`);

      try {
        await ctx.runExclusive('Running Causal Patching Sweep…', async () => {
          let merged = null;
          for (let bIdx = 0; bIdx < siteBatches.length; bIdx++) {
            const sitesBatch = siteBatches[bIdx];
            if (siteBatches.length > 1) {
              setBanner('sweep-status', `Sweeping site ${bIdx + 1}/${siteBatches.length}: ${sitesBatch[0]}…`);
            }
            const body = {
              prompt,
              condition_a: conditionA,
              condition_b: conditionB,
              target_condition: target,
              sites: sitesBatch,
              layers,
              alpha,
              cumulative,
              max_points: MAX_SWEEP_POINTS,
            };
            if (tokenPosition !== undefined) body.token_position = tokenPosition;
            const res = await ctx.api('compare/sweep', body);
            if (!merged) {
              merged = { ...res, sites: [...(res.sites || [])], points: [...(res.points || [])] };
            } else {
              for (const s of res.sites || []) {
                if (!merged.sites.includes(s)) merged.sites.push(s);
              }
              merged.points.push(...(res.points || []));
              // Keep worst-case control deltas across sequential calls
              const mc = merged.controls || {};
              const rc = res.controls || {};
              merged.controls = {
                ...mc,
                hooks_remaining_before: Math.max(mc.hooks_remaining_before ?? 0, rc.hooks_remaining_before ?? 0),
                hooks_remaining_after: Math.max(mc.hooks_remaining_after ?? 0, rc.hooks_remaining_after ?? 0),
                base_weights_unchanged: mc.base_weights_unchanged !== false && rc.base_weights_unchanged !== false,
                null_edit_max_abs_logit_delta: Math.max(mc.null_edit_max_abs_logit_delta ?? 0, rc.null_edit_max_abs_logit_delta ?? 0),
                restored_max_abs_logit_delta: Math.max(mc.restored_max_abs_logit_delta ?? 0, rc.restored_max_abs_logit_delta ?? 0),
              };
              if (res.vram_bytes !== undefined) merged.vram_bytes = Math.max(merged.vram_bytes ?? 0, res.vram_bytes);
            }
          }
          dState.sweepResult = merged;
          setBanner('sweep-status', '');
          renderCausalSweep();
        });
      } catch (err) {
        setBanner('sweep-status', `Causal sweep failed: ${err.message || err}`, true);
      } finally {
        syncBusy();
      }
    }

    function isLastBlockByConstruction(res, point) {
      const layers = Array.isArray(res?.layers) ? res.layers : [];
      const tokens = Array.isArray(res?.tokens) ? res.tokens : [];
      if (!layers.length || !tokens.length) return false;
      const modelDepth = ctx.getModelDepth?.();
      const finalLayer = Number.isSafeInteger(modelDepth) && modelDepth > 0
        ? modelDepth - 1
        : layers[layers.length - 1];
      const lastPos = tokens[tokens.length - 1].position ?? (tokens.length - 1);
      const sameModelHead = res.condition_a?.kind !== 'checkpoint' && res.condition_b?.kind !== 'checkpoint';
      return sameModelHead && point.site === 'block' && point.layer === finalLayer && res.token_position === lastPos;
    }

    function renderCausalSweep() {
      const res = dState.sweepResult;
      const box = $('sweep-results');
      if (!box) return;
      if (!res || !Array.isArray(res.points) || !res.points.length) {
        box.hidden = true;
        return;
      }
      box.hidden = false;

      // Controls bar
      const ctrlBar = $('sweep-controls-bar');
      if (ctrlBar) {
        ctrlBar.replaceChildren();
        ctrlBar.append(
          el('span', 'mlg-pill cond-a', `A: ${ctx.conditionSummaryLabel(res.condition_a, 'A')}`),
          el('span', 'mlg-pill cond-b', `B: ${ctx.conditionSummaryLabel(res.condition_b, 'B')}`),
          el('span', 'mlg-pill accent', `Target: ${String(res.target_condition).toUpperCase()} ← Donor ${String(res.donor_condition).toUpperCase()} (α=${fmtNum(res.alpha, 2)}${res.cumulative ? ', cumulative 0..L' : ''})`),
          el('span', 'mlg-pill', `pos: p${res.token_position}`),
        );
        appendControlsPills(ctrlBar, res.controls, res.vram_bytes);
      }

      // Baseline KPIs
      const kpiBox = $('sweep-baseline-kpis');
      if (kpiBox) {
        kpiBox.replaceChildren();
        const b = res.baseline || {};
        const top = res.top_token || {};
        const kpis = [
          ['Baseline KL(target‖donor)', fmtNum(b.kl_to_donor, 4)],
          ['Baseline JS Divergence', fmtNum(b.js_divergence, 4)],
          ['Baseline Total Variation', fmtNum(b.total_variation, 4)],
          ['Donor Top Token', top.text !== undefined ? `${visibleToken(top.text)} (target ${fmtPct(top.target_prob)} → donor ${fmtPct(top.donor_prob)})` : '—'],
        ];
        for (const [label, val] of kpis) {
          const card = el('div', 'compare-kpi');
          card.append(el('span', '', label), el('strong', '', val));
          kpiBox.append(card);
        }
      }

      // Caveat
      const caveat = $('sweep-caveat');
      if (caveat) {
        caveat.replaceChildren();
        caveat.append(
          el('strong', '', 'Causal Sweep Notes: '),
          document.createTextNode(res.note || 'Restoration = 100 * (1 - patched / baseline). Negative values indicate the patch moved target further from donor. Cells marked * (final block at last position) reach 100% by construction when sharing final_norm & lm_head.'),
        );
      }

      renderSweepHeatmap(res);
      renderPairedDiffHeatmap(res);
      renderSweepCurve(res);
      syncBusy();
    }

    function renderSweepHeatmap(res) {
      const head = $('sweep-hm-head');
      const body = $('sweep-hm-body');
      const legend = $('sweep-hm-legend');
      if (!head || !body) return;
      head.replaceChildren();
      body.replaceChildren();

      const layers = Array.isArray(res.layers) && res.layers.length
        ? [...res.layers].sort((a, b) => a - b)
        : Array.from(new Set(res.points.map((p) => p.layer))).sort((a, b) => a - b);
      const sites = Array.isArray(res.sites) && res.sites.length
        ? [...res.sites]
        : Array.from(new Set(res.points.map((p) => p.site)));
      const metric = dState.sweepMetric;
      const isRest = metric === 'js_restoration_pct' || metric === 'tv_restoration_pct';
      const isSignedProb = metric === 'top_token_delta_prob';

      const byKey = new Map(res.points.map((p) => [`${p.layer}:${p.site}`, p]));
      let maxAbsNeg = 25;
      let maxAbsOther = 0;
      for (const p of res.points) {
        const v = p[metric];
        if (typeof v === 'number' && Number.isFinite(v)) {
          if (v < 0) maxAbsNeg = Math.max(maxAbsNeg, Math.abs(v));
          maxAbsOther = Math.max(maxAbsOther, Math.abs(v));
        }
      }

      const htr = document.createElement('tr');
      htr.append(el('th', 'hm-layer', 'Layer'));
      for (const s of sites) htr.append(el('th', '', s));
      head.append(htr);

      for (const layer of layers) {
        const tr = document.createElement('tr');
        tr.append(el('th', 'hm-layer', `L${layer}`));
        for (const site of sites) {
          const td = document.createElement('td');
          const p = byKey.get(`${layer}:${site}`);
          if (!p) {
            td.append(el('span', 'hint', '—'));
          } else {
            const v = p[metric];
            const byConst = isLastBlockByConstruction(res, p);
            let bg = '#ecebe6';
            let txt = '—';
            if (typeof v === 'number' && Number.isFinite(v)) {
              if (isRest) {
                bg = restorationColor(v, maxAbsNeg);
                txt = `${fmtSigned(v, 3)}%${byConst ? '*' : ''}`;
              } else if (isSignedProb) {
                const norm = maxAbsOther > 0 ? v / maxAbsOther : 0;
                bg = norm >= 0 ? lerpHex('#e6e4dc', '#158a60', norm) : lerpHex('#e6e4dc', '#d63f2e', -norm);
                txt = `${fmtPct(v, true)}${byConst ? '*' : ''}`;
              } else {
                const mag = maxAbsOther > 0 ? v / maxAbsOther : 0;
                bg = rampColor(mag);
                txt = `${fmtNum(v, 3)}${byConst ? '*' : ''}`;
              }
            }
            const btn = el('button', `compare-hm-cell${byConst ? ' is-by-construction' : ''}`, txt);
            btn.type = 'button';
            btn.style.background = bg;
            btn.style.color = inkOn(bg);
            const lines = [
              `Layer ${layer} · ${site}${res.cumulative ? ` (cumulative 0..${layer})` : ''}`,
              `JS Restoration: ${p.js_restoration_pct === null ? '— (baseline JS ≈ 0)' : `${fmtSigned(p.js_restoration_pct, 4)}%`}`,
              `TV Restoration: ${p.tv_restoration_pct === null ? '— (baseline TV ≈ 0)' : `${fmtSigned(p.tv_restoration_pct, 4)}%`}`,
              `Donor top-token Δprob: ${fmtPct(p.top_token_delta_prob, true)}`,
              `KL(before‖after): ${fmtNum(p.kl_before_after, 4)} · Edit L2: ${fmtNum(p.edit_l2, 4)}`,
            ];
            if (byConst) {
              lines.push('* 100% by construction: patching final block at last token reaches donor when sharing final norm & unembed.');
            }
            btn.title = lines.join('\n');
            td.append(btn);
          }
          tr.append(td);
        }
        body.append(tr);
      }

      if (legend) {
        legend.replaceChildren();
        if (isRest) {
          legend.append(
            el('span', 'obs-swatch-label', 'Worsened (<0%): '),
            el('span', 'obs-swatch-box neg'),
            el('span', 'obs-swatch-label', '0%: '),
            el('span', 'obs-swatch-box zero'),
            el('span', 'obs-swatch-label', 'Restored (0..100%): '),
            el('span', 'obs-swatch-box pos'),
            el('span', 'obs-swatch-label', 'Overshoot (>100%): '),
            el('span', 'obs-swatch-box over'),
            el('span', 'hint', '· "—" = baseline divergence 0 · * = final block by construction'),
          );
        } else {
          legend.append(el('span', '', `Metric: ${metric} · Max |val| = ${fmtNum(maxAbsOther, 4)} · * = final block by construction`));
        }
      }
    }

    function sameConditionSpec(a, b) {
      if (!a || !b) return false;
      if (a.kind !== b.kind) return false;
      if (a.kind === 'base') return true;
      if (a.kind === 'checkpoint') return a.path === b.path;
      if (a.kind === 'adapter') {
        const sa = Array.isArray(a.rank_slice) ? a.rank_slice.join(':') : '';
        const sb = Array.isArray(b.rank_slice) ? b.rank_slice.join(':') : '';
        return a.adapter_id === b.adapter_id && Number(a.scale ?? 1) === Number(b.scale ?? 1) && sa === sb;
      }
      if (a.kind === 'adapter_recipe') {
        const ta = Array.isArray(a.adapters) ? a.adapters : [];
        const tb = Array.isArray(b.adapters) ? b.adapters : [];
        if (!ta.length || ta.length !== tb.length) return false;
        const norm = (terms) => terms.map((t) => {
          const sc = Number(t.scale ?? 1);
          const normScale = sc === 0 ? 0 : sc;
          const sl = Array.isArray(t.rank_slice) ? t.rank_slice.join(':') : '';
          return `${t.adapter_id}\0${normScale}\0${sl}`;
        }).sort();
        const na = norm(ta);
        const nb = norm(tb);
        return na.every((v, idx) => v === nb[idx]);
      }
      return false;
    }

    function renderPairedDiffHeatmap(res) {
      const head = $('sweep-diff-head');
      const body = $('sweep-diff-body');
      const heading = $('sweep-diff-heading');
      const sub = $('sweep-diff-sub');
      if (!head || !body) return;
      head.replaceChildren();
      body.replaceChildren();

      const cmp = ctx.getState().compareResult;
      const cmpDiffs = Array.isArray(cmp?.layer_diffs) ? cmp.layer_diffs : [];
      const useCompareDiffs = cmpDiffs.length > 0
        && cmp?.prompt === res.prompt
        && sameConditionSpec(cmp.condition_a, res.condition_a)
        && sameConditionSpec(cmp.condition_b, res.condition_b);

      const layers = Array.isArray(res.layers) && res.layers.length
        ? [...res.layers].sort((a, b) => a - b)
        : Array.from(new Set(res.points.map((p) => p.layer))).sort((a, b) => a - b);
      const sites = Array.isArray(res.sites) && res.sites.length
        ? [...res.sites]
        : Array.from(new Set(res.points.map((p) => p.site)));

      if (heading) heading.textContent = useCompareDiffs ? 'Paired Raw Activation Diff (L2 Δ from Compare)' : 'Paired Patch Edit L2 Magnitude';
      if (sub) {
        sub.textContent = useCompareDiffs
          ? 'Compare large raw activation diffs (right) against low causal restoration (left) to spot epiphenomenal drift.'
          : 'Showing sweep patch edit L2 norms. Run Side-by-Side Diff on this prompt to pair full layer×site L2 diffs here.';
      }

      const map = new Map();
      let maxVal = 0;
      if (useCompareDiffs) {
        for (const d of cmpDiffs) {
          map.set(`${d.layer}:${d.site}`, d.l2_diff);
          if (Number.isFinite(d.l2_diff) && d.l2_diff > maxVal) maxVal = d.l2_diff;
        }
      } else {
        for (const p of res.points) {
          map.set(`${p.layer}:${p.site}`, p.edit_l2);
          if (Number.isFinite(p.edit_l2) && p.edit_l2 > maxVal) maxVal = p.edit_l2;
        }
      }

      const htr = document.createElement('tr');
      htr.append(el('th', 'hm-layer', 'Layer'));
      for (const s of sites) htr.append(el('th', '', s));
      head.append(htr);

      for (const layer of layers) {
        const tr = document.createElement('tr');
        tr.append(el('th', 'hm-layer', `L${layer}`));
        for (const site of sites) {
          const td = document.createElement('td');
          const v = map.get(`${layer}:${site}`);
          if (typeof v !== 'number' || !Number.isFinite(v)) {
            td.append(el('span', 'hint', '—'));
          } else {
            const bg = rampColor(maxVal > 0 ? v / maxVal : 0);
            const cellBtn = el('span', 'compare-hm-cell', fmtNum(v, 3));
            cellBtn.style.background = bg;
            cellBtn.style.color = inkOn(bg);
            cellBtn.title = `Layer ${layer} · ${site} · ${useCompareDiffs ? 'Activation L2 Δ' : 'Patch Edit L2'}: ${fmtNum(v, 5)}`;
            td.append(cellBtn);
          }
          tr.append(td);
        }
        body.append(tr);
      }
    }

    function renderSweepCurve(res) {
      const legend = $('sweep-curve-legend');
      const box = $('sweep-curve-svg');
      if (!box) return;
      box.replaceChildren();
      if (legend) legend.replaceChildren();

      const metric = dState.sweepMetric;
      const isRest = metric === 'js_restoration_pct' || metric === 'tv_restoration_pct';
      const layers = [...(res.layers || [])].sort((a, b) => a - b);
      const sites = res.sites || ['block'];
      const COLORS = { attention: '#2a78d6', mlp: '#eb6834', block: '#1a1a19' };

      const vals = res.points.map((p) => p[metric]).filter((v) => typeof v === 'number' && Number.isFinite(v));
      if (!vals.length) {
        box.append(el('p', 'hint', 'No finite values for this metric (baseline divergence may be 0).'));
        return;
      }

      let minY = Math.min(0, ...vals);
      let maxY = Math.max(isRest ? 100 : 0.01, ...vals);
      if (maxY - minY < 1e-9) { maxY = minY + 1; }

      if (legend) {
        for (const s of sites) {
          const item = el('span', 'compare-curve-key');
          const sw = el('span', 'compare-curve-swatch');
          sw.style.background = COLORS[s] || '#555';
          item.append(sw, document.createTextNode(s));
          legend.append(item);
        }
      }

      const W = 740;
      const H = 220;
      const pad = { top: 18, right: 20, bottom: 32, left: 60 };
      const plotW = W - pad.left - pad.right;
      const plotH = H - pad.top - pad.bottom;
      const xFor = (idx) => (layers.length <= 1 ? pad.left + plotW / 2 : pad.left + (idx / (layers.length - 1)) * plotW);
      const yFor = (val) => pad.top + plotH - ((val - minY) / (maxY - minY)) * plotH;

      const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `Causal sweep ${metric} by layer` });

      for (let i = 0; i <= 4; i++) {
        const frac = i / 4;
        const val = minY + (maxY - minY) * frac;
        const y = yFor(val);
        svg.append(svgEl('line', { x1: pad.left, y1: y, x2: W - pad.right, y2: y, stroke: '#e2e0d8', 'stroke-width': 1, 'stroke-dasharray': '3 3' }));
        const t = svgEl('text', { x: pad.left - 8, y: y + 3.5, 'text-anchor': 'end', fill: '#6b6a66', 'font-size': 10, 'font-family': 'var(--mono)' });
        t.textContent = isRest ? `${fmtNum(val, 3)}%` : fmtNum(val, 3);
        svg.append(t);
      }

      // Reference zero line and 100% line
      const y0 = yFor(0);
      svg.append(svgEl('line', { x1: pad.left, y1: y0, x2: W - pad.right, y2: y0, stroke: '#6b6a66', 'stroke-width': 1.2 }));
      if (isRest && maxY >= 100) {
        const y100 = yFor(100);
        svg.append(svgEl('line', { x1: pad.left, y1: y100, x2: W - pad.right, y2: y100, stroke: '#158a60', 'stroke-width': 1, 'stroke-dasharray': '4 3', opacity: 0.7 }));
      }

      const step = Math.max(1, Math.ceil(layers.length / 12));
      layers.forEach((l, idx) => {
        if (idx % step === 0 || idx === layers.length - 1) {
          const tx = svgEl('text', { x: xFor(idx), y: H - 10, 'text-anchor': 'middle', fill: '#6b6a66', 'font-size': 10, 'font-family': 'var(--mono)' });
          tx.textContent = `L${l}`;
          svg.append(tx);
        }
      });

      const byKey = new Map(res.points.map((p) => [`${p.layer}:${p.site}`, p]));
      for (const s of sites) {
        const color = COLORS[s] || '#555';
        const pts = [];
        layers.forEach((l, idx) => {
          const p = byKey.get(`${l}:${s}`);
          const v = p ? p[metric] : null;
          if (typeof v === 'number' && Number.isFinite(v)) {
            pts.push({ layer: l, x: xFor(idx), y: yFor(v), val: v, p });
          }
        });
        if (pts.length > 1) {
          svg.append(svgEl('polyline', {
            fill: 'none', stroke: color, 'stroke-width': s === 'block' ? 2.2 : 1.7,
            points: pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' '),
          }));
        }
        for (const pt of pts) {
          const byConst = isLastBlockByConstruction(res, pt.p);
          const c = svgEl('circle', {
            cx: pt.x.toFixed(1), cy: pt.y.toFixed(1),
            r: byConst ? 4.5 : 3.2,
            fill: byConst ? '#ffffff' : color,
            stroke: color, 'stroke-width': byConst ? 2 : 1,
          });
          const title = svgEl('title', {});
          title.textContent = `L${pt.layer} · ${s}: ${isRest ? `${fmtSigned(pt.val, 3)}%` : fmtNum(pt.val, 4)}${byConst ? '\n(* 100% by construction at final block)' : ''}`;
          c.append(title);
          svg.append(c);
        }
      }
      box.append(svg);
    }

    /* ====================================================================
       3. LORA WEIGHT-SPACE SPECTRAL & SUBSPACE X-RAY
       ==================================================================== */

    function syncSpectralAdapterSelects() {
      const adapters = ctx.getState().adaptersState.adapters || [];
      const selA = $('spectral-adapter-a');
      const selB = $('spectral-adapter-b');
      if (!selA || !selB) return;

      const prevA = selA.value;
      const prevB = selB.value;
      selA.replaceChildren();
      selB.replaceChildren();

      const noneOpt = document.createElement('option');
      noneOpt.value = '';
      noneOpt.textContent = 'Single-adapter spectral X-ray only';
      selB.append(noneOpt);

      if (!adapters.length) {
        const opt = document.createElement('option');
        opt.value = '';
        opt.textContent = 'No LoRA adapters loaded…';
        selA.append(opt);
        return;
      }

      for (const a of adapters) {
        const label = `${a.label || a.adapter_id} (r=${a.rank ?? '?'})`;
        const optA = document.createElement('option');
        optA.value = a.adapter_id;
        optA.textContent = label;
        selA.append(optA);

        const optB = document.createElement('option');
        optB.value = a.adapter_id;
        optB.textContent = label;
        selB.append(optB);
      }

      selA.value = prevA && adapters.some((a) => a.adapter_id === prevA) ? prevA : adapters[0].adapter_id;
      if (prevB && adapters.some((a) => a.adapter_id === prevB)) {
        selB.value = prevB;
      } else if (adapters.length >= 2) {
        const second = adapters.find((a) => a.adapter_id !== selA.value);
        if (second) selB.value = second.adapter_id;
      }
      renderAblationPresets();
    }

    function renderAblationPresets() {
      const bar = $('spectral-ablate-presets');
      if (!bar) return;
      bar.replaceChildren();
      const adapters = ctx.getState().adaptersState.adapters || [];
      const id = $('spectral-adapter-a')?.value;
      const adapter = adapters.find((a) => a.adapter_id === id) || adapters[0];
      const rank = Number(adapter?.rank) || 16;

      bar.append(el('span', 'compare-recipes-label', '1-click rank slices:'));
      const presets = [
        ['Rank 1 [0:1]', 0, 1],
        ['Top 2 [0:2]', 0, Math.min(2, rank)],
        ['Top 4 [0:4]', 0, Math.min(4, rank)],
        ['Tail [1:r] (control)', 1, Math.max(2, rank)],
        ['Tail [4:r]', Math.min(4, Math.max(1, rank - 1)), Math.max(2, rank)],
        ['Full [0:r]', 0, rank],
      ];
      for (const [label, start, end] of presets) {
        if (end <= start) continue;
        const btn = el('button', 'compare-recipe-btn', label);
        btn.type = 'button';
        btn.addEventListener('click', () => {
          if ($('spectral-ablate-start')) $('spectral-ablate-start').value = String(start);
          if ($('spectral-ablate-end')) $('spectral-ablate-end').value = String(end);
        });
        bar.append(btn);
      }
    }

    function applySpectralAblation(andRun = false) {
      const adapterId = $('spectral-adapter-a')?.value;
      if (!adapterId) {
        setBanner('spectral-status', 'Load and select a primary LoRA adapter first.', true);
        return;
      }
      const side = $('spectral-ablate-side')?.value || 'b';
      const start = Number($('spectral-ablate-start')?.value);
      const end = Number($('spectral-ablate-end')?.value);
      if (!Number.isSafeInteger(start) || !Number.isSafeInteger(end) || start < 0 || end <= start) {
        setBanner('spectral-status', 'Rank slice start/end must be integers with 0 <= start < end.', true);
        return;
      }
      const condCfg = { kind: 'adapter', adapter_id: adapterId, scale: 1.0, rank_slice: [start, end] };
      if (side === 'a') {
        ctx.applyQuickRecipe(condCfg, null);
      } else {
        ctx.applyQuickRecipe(null, condCfg);
      }
      ctx.setObsTab('diff');
      if (andRun) {
        ctx.runCompare(false);
      }
    }

    async function runSpectralAnalysis() {
      const adapterId = $('spectral-adapter-a')?.value;
      if (!adapterId) {
        setBanner('spectral-status', 'Load at least one LoRA adapter first.', true);
        return;
      }
      const compareId = $('spectral-adapter-b')?.value || '';
      const topK = Number($('spectral-topk')?.value || 8);
      if (!Number.isSafeInteger(topK) || topK < 1 || topK > 32) {
        setBanner('spectral-status', 'Top-K singular values must be an integer from 1 to 32.', true);
        return;
      }
      const body = { adapter_id: adapterId, top_k_sv: topK };
      if (compareId) body.compare_adapter_id = compareId;

      setBanner('spectral-status', 'Computing exact O(r²d) QR/SVD LoRA spectra (0 forward passes)…');
      try {
        await ctx.runExclusive('Analyzing LoRA weight-space spectra…', async () => {
          const res = await ctx.api('adapters/analyze', body);
          dState.spectralResult = res;
          // Auto-select Weight-Update Alignment if comparing two adapters and metric was default
          if (res.comparison && ['frobenius_norm'].includes(dState.spectralMetric)) {
            dState.spectralMetric = 'frobenius_cosine';
            if ($('spectral-metric')) $('spectral-metric').value = 'frobenius_cosine';
          } else if (!res.comparison && ['frobenius_cosine', 'subspace_overlap_u', 'subspace_overlap_v', 'norm_ratio'].includes(dState.spectralMetric)) {
            dState.spectralMetric = 'frobenius_norm';
            if ($('spectral-metric')) $('spectral-metric').value = 'frobenius_norm';
          }
          const mods = Array.isArray(res.modules) ? res.modules : [];
          if (mods.length && !mods.some((m) => m.path === dState.spectralSelectedPath)) {
            const topMod = [...mods].sort((a, b) => (b.frobenius_norm || 0) - (a.frobenius_norm || 0))[0];
            dState.spectralSelectedPath = topMod.path;
          }
          setBanner('spectral-status', '');
          renderSpectralAnalysis();
        });
      } catch (err) {
        setBanner('spectral-status', `Spectral analysis failed: ${err.message || err}`, true);
      } finally {
        syncBusy();
      }
    }

    function renderSpectralAnalysis() {
      const res = dState.spectralResult;
      const box = $('spectral-results');
      if (!box) return;
      if (!res || !Array.isArray(res.modules) || !res.modules.length) {
        box.hidden = true;
        return;
      }
      box.hidden = false;

      // Summary KPIs
      const kpiBox = $('spectral-summary-kpis');
      if (kpiBox) {
        kpiBox.replaceChildren();
        const s = res.summary || {};
        const kpis = [
          ['Total ‖ΔW‖_F', fmtNum(s.total_frobenius, 4)],
          ['Mean Effective Rank', s.mean_effective_rank === null ? '—' : fmtNum(s.mean_effective_rank, 3)],
          ['Adapted Modules', String(res.modules.length)],
        ];
        if (res.comparison?.summary) {
          const cs = res.comparison.summary;
          kpis.push(['Weight-Update Alignment (cos)', cs.frobenius_cosine === null ? '—' : fmtSigned(cs.frobenius_cosine, 4)]);
          kpis.push(['Global Norm Ratio (2 / 1)', cs.norm_ratio === null ? '—' : fmtNum(cs.norm_ratio, 4)]);
          kpis.push(['Shared Modules', String(cs.shared_modules ?? 0)]);
        }
        for (const [label, val] of kpis) {
          const card = el('div', 'compare-kpi');
          card.append(el('span', '', label), el('strong', '', val));
          kpiBox.append(card);
        }
      }

      // Caveat note
      const caveat = $('spectral-caveat');
      if (caveat) {
        caveat.replaceChildren();
        if (res.comparison) {
          caveat.append(
            el('strong', '', 'Weight-Update Alignment Scope: '),
            document.createTextNode(res.comparison.note || 'frobenius_cosine measures weight-update alignment only; it does not establish faithful distillation or separate circuits. Compare subspace overlaps against their random chance levels.'),
          );
          if ((res.comparison.only_in_first?.length || 0) + (res.comparison.only_in_second?.length || 0) > 0) {
            caveat.append(el('div', 'hint',
              `Non-overlapping modules: ${res.comparison.only_in_first?.length || 0} only in primary, ${res.comparison.only_in_second?.length || 0} only in secondary.`));
          }
        } else {
          caveat.append(
            el('strong', '', 'Spectral X-Ray Note: '),
            document.createTextNode(res.note || 'Updates are measured at adapter scale 1 before any condition scale.'),
          );
        }
      }

      // Projection energy share bars
      const projBars = $('spectral-proj-bars');
      if (projBars) {
        projBars.replaceChildren();
        const energy = res.summary?.module_energy || {};
        const entries = Object.entries(energy).sort((a, b) => (b[1] ?? 0) - (a[1] ?? 0));
        if (entries.length) {
          projBars.append(el('span', 'compare-recipes-label', 'Frobenius energy by projection:'));
          for (const [proj, frac] of entries) {
            const pill = el('span', 'mlg-pill', `${proj}: ${frac === null ? '—' : `${(frac * 100).toFixed(1)}%`}`);
            projBars.append(pill);
          }
        }
      }

      renderSpectralMatrix(res);
      renderSpectralSpectrum(res);
      renderAblationPresets();
      syncBusy();
    }

    function renderSpectralMatrix(res) {
      const head = $('spectral-hm-head');
      const body = $('spectral-hm-body');
      const legend = $('spectral-hm-legend');
      const titleEl = $('spectral-matrix-title');
      if (!head || !body) return;
      head.replaceChildren();
      body.replaceChildren();

      const metric = dState.spectralMetric;
      const isCompareMetric = ['frobenius_cosine', 'subspace_overlap_u', 'subspace_overlap_v', 'norm_ratio'].includes(metric);
      const pairByPath = new Map((res.comparison?.modules || []).map((p) => [p.path, p]));
      const modByKey = new Map();

      const layerSet = new Set();
      const projSet = new Set();
      let maxVal = 0;

      for (const m of res.modules) {
        const layerKey = m.layer === null || m.layer === undefined ? -1 : m.layer;
        layerSet.add(layerKey);
        projSet.add(m.proj);
        modByKey.set(`${layerKey}:${m.proj}`, m);
        const pair = pairByPath.get(m.path);
        const v = isCompareMetric ? pair?.[metric] : m[metric];
        if (typeof v === 'number' && Number.isFinite(v) && Math.abs(v) > maxVal) maxVal = Math.abs(v);
      }

      const layers = Array.from(layerSet).sort((a, b) => a - b);
      const projs = Array.from(projSet).sort((a, b) => {
        const ia = PROJ_ORDER.indexOf(a);
        const ib = PROJ_ORDER.indexOf(b);
        if (ia >= 0 && ib >= 0) return ia - ib;
        if (ia >= 0) return -1;
        if (ib >= 0) return 1;
        return a.localeCompare(b);
      });

      const titles = {
        frobenius_norm: 'Layer × Projection · Frobenius Energy ‖ΔW‖_F',
        effective_rank: 'Layer × Projection · Effective Rank (exp Shannon H)',
        energy_top1: 'Layer × Projection · Top-1 Singular Value Energy Share',
        energy_top4: 'Layer × Projection · Top-4 Singular Value Energy Share',
        frobenius_cosine: 'Layer × Projection · Cross-Adapter Weight-Update Alignment (Frobenius cos)',
        subspace_overlap_u: 'Layer × Projection · Left Principal Subspace Overlap (U)',
        subspace_overlap_v: 'Layer × Projection · Right Principal Subspace Overlap (V)',
        norm_ratio: 'Layer × Projection · Norm Ratio (‖ΔW₂‖_F / ‖ΔW₁‖_F)',
      };
      if (titleEl) titleEl.textContent = titles[metric] || 'Layer × Projection Matrix';

      const htr = document.createElement('tr');
      htr.append(el('th', 'hm-layer', 'Layer'));
      for (const p of projs) htr.append(el('th', '', p));
      head.append(htr);

      for (const layer of layers) {
        const tr = document.createElement('tr');
        tr.append(el('th', 'hm-layer', layer < 0 ? 'other' : `L${layer}`));
        for (const proj of projs) {
          const td = document.createElement('td');
          const m = modByKey.get(`${layer}:${proj}`);
          if (!m) {
            td.append(el('span', 'hint', '—'));
          } else {
            const pair = pairByPath.get(m.path);
            const rawVal = isCompareMetric ? pair?.[metric] : m[metric];
            const isNull = rawVal === null || rawVal === undefined || !Number.isFinite(rawVal);

            let bg = '#ecebe6';
            let txt = '—';
            if (!isNull) {
              if (metric === 'frobenius_cosine') {
                bg = alignmentColor(rawVal);
                txt = fmtSigned(rawVal, 3);
              } else if (metric === 'energy_top1' || metric === 'energy_top4') {
                bg = rampColor(rawVal);
                txt = `${(rawVal * 100).toFixed(0)}%`;
              } else if (metric === 'subspace_overlap_u' || metric === 'subspace_overlap_v') {
                bg = rampColor(rawVal);
                txt = fmtNum(rawVal, 3);
              } else {
                bg = rampColor(maxVal > 0 ? rawVal / maxVal : 0);
                txt = fmtNum(rawVal, 3);
              }
            }

            const btn = el('button', 'compare-hm-cell', txt);
            btn.type = 'button';
            btn.style.background = bg;
            btn.style.color = inkOn(bg);
            btn.setAttribute('aria-current', String(m.path === dState.spectralSelectedPath));
            const tips = [
              `${m.path}`,
              `Rank: ${m.rank} (numerical: ${m.numerical_rank}, effective: ${m.effective_rank === null ? '—' : fmtNum(m.effective_rank, 3)})`,
              `‖ΔW‖_F: ${fmtNum(m.frobenius_norm, 4)} · Top-1 energy: ${m.energy_top1 === null ? '—' : `${(m.energy_top1 * 100).toFixed(1)}%`}`,
            ];
            if (pair) {
              tips.push(`Weight-update alignment (cos): ${pair.frobenius_cosine === null ? '—' : fmtSigned(pair.frobenius_cosine, 4)}`);
              tips.push(`U overlap: ${pair.subspace_overlap_u === null ? '—' : `${fmtNum(pair.subspace_overlap_u, 4)} (chance ${fmtNum(pair.subspace_overlap_u_chance, 4)})`}`);
              tips.push(`V overlap: ${pair.subspace_overlap_v === null ? '—' : `${fmtNum(pair.subspace_overlap_v, 4)} (chance ${fmtNum(pair.subspace_overlap_v_chance, 4)})`}`);
              tips.push(`Norm ratio: ${pair.norm_ratio === null ? '—' : fmtNum(pair.norm_ratio, 4)}`);
            }
            btn.title = tips.join('\n');
            btn.addEventListener('click', () => {
              dState.spectralSelectedPath = m.path;
              renderSpectralMatrix(res);
              renderSpectralSpectrum(res);
            });
            td.append(btn);
          }
          tr.append(td);
        }
        body.append(tr);
      }

      if (legend) {
        legend.replaceChildren();
        if (metric === 'frobenius_cosine') {
          legend.append(
            el('span', 'obs-swatch-label', 'Opposing update (−1): '),
            el('span', 'obs-swatch-box align-neg'),
            el('span', 'obs-swatch-label', 'Near-orthogonal (0): '),
            el('span', 'obs-swatch-box zero'),
            el('span', 'obs-swatch-label', 'Aligned update (+1): '),
            el('span', 'obs-swatch-box align-pos'),
            el('span', 'hint', '· "—" = zero-norm module'),
          );
        } else {
          legend.append(el('span', '', `Scale (${metric}): 0 → ${fmtNum(maxVal, 4)} · "—" = undefined / zero-norm`));
        }
      }
    }

    function renderSpectralSpectrum(res) {
      const sub = $('spectral-sv-sub');
      const kpiBox = $('spectral-sv-kpis');
      const svgBox = $('spectral-sv-svg');
      if (!svgBox) return;
      svgBox.replaceChildren();
      if (kpiBox) kpiBox.replaceChildren();

      const mod = res.modules.find((m) => m.path === dState.spectralSelectedPath) || res.modules[0];
      if (!mod) return;
      const pair = (res.comparison?.modules || []).find((p) => p.path === mod.path) || null;

      if (sub) sub.textContent = `${mod.path} (nominal rank r=${mod.rank}, numerical rank=${mod.numerical_rank})`;

      if (kpiBox) {
        const kpis = [
          ['‖ΔW‖_F', fmtNum(mod.frobenius_norm, 4)],
          ['Effective Rank', mod.effective_rank === null ? '—' : fmtNum(mod.effective_rank, 3)],
          ['Top-1 / Top-4 Energy', `${mod.energy_top1 === null ? '—' : `${(mod.energy_top1 * 100).toFixed(1)}%`} / ${mod.energy_top4 === null ? '—' : `${(mod.energy_top4 * 100).toFixed(1)}%`}`],
        ];
        if (pair) {
          kpis.push(['Weight-Update Cos', pair.frobenius_cosine === null ? '—' : fmtSigned(pair.frobenius_cosine, 4)]);
          kpis.push(['U Overlap (vs chance)', pair.subspace_overlap_u === null ? '—' : `${fmtNum(pair.subspace_overlap_u, 3)} (${fmtNum(pair.subspace_overlap_u_chance, 3)})`]);
          kpis.push(['V Overlap (vs chance)', pair.subspace_overlap_v === null ? '—' : `${fmtNum(pair.subspace_overlap_v, 3)} (${fmtNum(pair.subspace_overlap_v_chance, 3)})`]);
        }
        for (const [label, val] of kpis) {
          const card = el('div', 'compare-kpi');
          card.append(el('span', '', label), el('strong', '', val));
          kpiBox.append(card);
        }
      }

      const svs = Array.isArray(mod.top_singular_values) ? mod.top_singular_values : [];
      if (!svs.length) {
        svgBox.append(el('p', 'hint', 'No singular values returned.'));
        return;
      }

      const maxSv = Math.max(1e-12, ...svs);
      const totalEnergy = mod.frobenius_norm > 0 ? mod.frobenius_norm ** 2 : svs.reduce((acc, v) => acc + v * v, 0);

      const W = 440;
      const H = 190;
      const pad = { top: 18, right: 44, bottom: 28, left: 48 };
      const plotW = W - pad.left - pad.right;
      const plotH = H - pad.top - pad.bottom;

      const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `Singular value spectrum for ${mod.path}` });

      for (let i = 0; i <= 4; i++) {
        const frac = i / 4;
        const y = pad.top + plotH * (1 - frac);
        svg.append(svgEl('line', { x1: pad.left, y1: y, x2: W - pad.right, y2: y, stroke: '#e2e0d8', 'stroke-width': 1, 'stroke-dasharray': i === 0 ? '' : '3 3' }));
        const t = svgEl('text', { x: pad.left - 6, y: y + 3.5, 'text-anchor': 'end', fill: '#6b6a66', 'font-size': 9.5, 'font-family': 'var(--mono)' });
        t.textContent = fmtNum(maxSv * frac, 3);
        svg.append(t);
      }

      const barGap = 4;
      const barW = Math.max(6, (plotW - barGap * (svs.length - 1)) / svs.length);
      let cum = 0;
      const cumPts = [];

      svs.forEach((sv, idx) => {
        const x = pad.left + idx * (barW + barGap);
        const h = (sv / maxSv) * plotH;
        const y = pad.top + plotH - h;
        const rect = svgEl('rect', { x: x.toFixed(1), y: y.toFixed(1), width: barW.toFixed(1), height: Math.max(1, h).toFixed(1), rx: 2, fill: idx === 0 ? '#1c5cab' : '#6da7ec' });
        const title = svgEl('title', {});
        cum += sv * sv;
        const cumPct = totalEnergy > 0 ? (cum / totalEnergy) * 100 : 0;
        title.textContent = `σ_${idx + 1} = ${fmtNum(sv, 5)}\nCumulative energy: ${cumPct.toFixed(1)}%`;
        rect.append(title);
        svg.append(rect);

        const cx = x + barW / 2;
        const cy = pad.top + plotH - Math.min(1, totalEnergy > 0 ? cum / totalEnergy : 0) * plotH;
        cumPts.push(`${cx.toFixed(1)},${cy.toFixed(1)}`);

        const lx = svgEl('text', { x: cx.toFixed(1), y: H - 8, 'text-anchor': 'middle', fill: '#6b6a66', 'font-size': 9.5, 'font-family': 'var(--mono)' });
        lx.textContent = `σ${idx + 1}`;
        svg.append(lx);
      });

      if (cumPts.length > 1) {
        svg.append(svgEl('polyline', { fill: 'none', stroke: '#eb6834', 'stroke-width': 2, points: cumPts.join(' ') }));
      }
      const rLabel = svgEl('text', { x: W - pad.right + 4, y: pad.top + 8, fill: '#eb6834', 'font-size': 9.5, 'font-family': 'var(--mono)' });
      rLabel.textContent = '100%';
      svg.append(rLabel);

      svgBox.append(svg);
    }

    /* ====================================================================
       4. LATENT DISTILLATION TRIAD & 2D/3D SVD TRAJECTORY
       ==================================================================== */

    function syncTriadAdapterOptions() {
      const adapters = ctx.getState().adaptersState.adapters || [];
      const anchorSel = $('triad-anchor-adapter');
      if (anchorSel) {
        const prev = anchorSel.value;
        anchorSel.replaceChildren();
        for (const a of adapters) {
          const opt = document.createElement('option');
          opt.value = a.adapter_id;
          opt.textContent = `${a.label || a.adapter_id} (r=${a.rank ?? '?'})`;
          anchorSel.append(opt);
        }
        if (prev && adapters.some((a) => a.adapter_id === prev)) anchorSel.value = prev;
      }

      // Initialize default triad conditions once adapters appear (including upgrading placeholder [base, base])
      const onlyBasePlaceholders = dState.triadConditions.length > 0 && dState.triadConditions.every((c) => c.kind === 'base');
      if (!dState.triadConditions.length || (onlyBasePlaceholders && adapters.length > 0)) {
        if (adapters.length >= 2) {
          dState.triadConditions = adapters.slice(0, Math.min(4, adapters.length)).map((a) => ({
            kind: 'adapter', adapter_id: a.adapter_id, scale: 1.0, rank_slice: '',
          }));
        } else if (adapters.length === 1) {
          dState.triadConditions = [
            { kind: 'adapter', adapter_id: adapters[0].adapter_id, scale: 0.5, rank_slice: '' },
            { kind: 'adapter', adapter_id: adapters[0].adapter_id, scale: 1.0, rank_slice: '' },
            { kind: 'adapter', adapter_id: adapters[0].adapter_id, scale: -1.0, rank_slice: '' },
          ];
        } else {
          dState.triadConditions = [{ kind: 'base' }, { kind: 'base' }];
        }
      } else if (adapters.length) {
        // Ensure any adapter condition still points to a valid adapter
        for (const c of dState.triadConditions) {
          if (c.kind === 'adapter' && !adapters.some((a) => a.adapter_id === c.adapter_id)) {
            c.adapter_id = adapters[0].adapter_id;
          }
        }
      }
      renderTriadPresets();
      renderTriadConditionsList();
    }

    function renderTriadPresets() {
      const bar = $('triad-presets-bar');
      if (!bar) return;
      const adapters = ctx.getState().adaptersState.adapters || [];
      bar.replaceChildren();
      if (!adapters.length) {
        bar.hidden = true;
        return;
      }
      bar.hidden = false;
      bar.append(el('span', 'compare-recipes-label', 'Triad presets:'));

      const first = adapters[0];
      if (adapters.length >= 2) {
        const btnAll = el('button', 'compare-recipe-btn', `All loaded adapters (${Math.min(7, adapters.length)}) vs Base`);
        btnAll.type = 'button';
        btnAll.addEventListener('click', () => {
          if ($('triad-anchor-kind')) $('triad-anchor-kind').value = 'base';
          if ($('triad-anchor-adapter-wrap')) $('triad-anchor-adapter-wrap').hidden = true;
          dState.triadConditions = adapters.slice(0, 7).map((a) => ({
            kind: 'adapter', adapter_id: a.adapter_id, scale: 1.0, rank_slice: '',
          }));
          renderTriadConditionsList();
        });
        bar.append(btnAll);
      }

      const btnScale = el('button', 'compare-recipe-btn', `Scale Sweep: ${first.label || first.adapter_id} (−1, 0.25, 0.5, 1, 1.5)`);
      btnScale.type = 'button';
      btnScale.addEventListener('click', () => {
        if ($('triad-anchor-kind')) $('triad-anchor-kind').value = 'base';
        if ($('triad-anchor-adapter-wrap')) $('triad-anchor-adapter-wrap').hidden = true;
        dState.triadConditions = [-1.0, 0.25, 0.5, 1.0, 1.5].map((sc) => ({
          kind: 'adapter', adapter_id: first.adapter_id, scale: sc, rank_slice: '',
        }));
        renderTriadConditionsList();
      });
      bar.append(btnScale);

      const rank = Number(first.rank) || 16;
      if (rank >= 4) {
        const btnRank = el('button', 'compare-recipe-btn', `Rank Surgery Triad: ${first.label || first.adapter_id} (Full vs r[0:1] vs r[1:${rank}])`);
        btnRank.type = 'button';
        btnRank.addEventListener('click', () => {
          if ($('triad-anchor-kind')) $('triad-anchor-kind').value = 'base';
          if ($('triad-anchor-adapter-wrap')) $('triad-anchor-adapter-wrap').hidden = true;
          dState.triadConditions = [
            { kind: 'adapter', adapter_id: first.adapter_id, scale: 1.0, rank_slice: '' },
            { kind: 'adapter', adapter_id: first.adapter_id, scale: 1.0, rank_slice: '0:1' },
            { kind: 'adapter', adapter_id: first.adapter_id, scale: 1.0, rank_slice: `1:${rank}` },
          ];
          renderTriadConditionsList();
        });
        bar.append(btnRank);
      }
    }

    function renderTriadConditionsList() {
      const box = $('triad-conditions-list');
      if (!box) return;
      box.replaceChildren();
      const adapters = ctx.getState().adaptersState.adapters || [];

      dState.triadConditions.forEach((cond, idx) => {
        const row = el('div', 'triad-cond-row');
        const badge = el('span', 'triad-color-dot');
        badge.style.background = PALETTE[idx % PALETTE.length];
        row.append(badge, el('strong', 'triad-cond-idx', `C${idx}`));

        const kindSel = document.createElement('select');
        for (const [v, l] of [['adapter', 'LoRA Adapter'], ['base', 'Base model']]) {
          const opt = document.createElement('option');
          opt.value = v;
          opt.textContent = l;
          kindSel.append(opt);
        }
        kindSel.value = cond.kind === 'adapter' && adapters.length ? 'adapter' : 'base';
        cond.kind = kindSel.value;
        kindSel.addEventListener('change', () => {
          cond.kind = kindSel.value;
          if (cond.kind === 'adapter' && !cond.adapter_id && adapters.length) cond.adapter_id = adapters[0].adapter_id;
          renderTriadConditionsList();
        });
        row.append(kindSel);

        if (cond.kind === 'adapter') {
          const adSel = document.createElement('select');
          for (const a of adapters) {
            const opt = document.createElement('option');
            opt.value = a.adapter_id;
            opt.textContent = `${a.label || a.adapter_id}`;
            adSel.append(opt);
          }
          if (!cond.adapter_id && adapters.length) cond.adapter_id = adapters[0].adapter_id;
          adSel.value = cond.adapter_id || '';
          adSel.addEventListener('change', () => { cond.adapter_id = adSel.value; });

          const scaleIn = document.createElement('input');
          scaleIn.type = 'number';
          scaleIn.step = '0.1';
          scaleIn.min = '-4';
          scaleIn.max = '4';
          scaleIn.value = String(cond.scale ?? 1.0);
          scaleIn.title = 'Adapter scale';
          scaleIn.setAttribute('aria-label', `Condition ${idx} scale`);
          scaleIn.addEventListener('input', () => { cond.scale = Number(scaleIn.value); });

          const sliceIn = document.createElement('input');
          sliceIn.type = 'text';
          sliceIn.placeholder = 'rank_slice (e.g. 0:1)';
          sliceIn.value = cond.rank_slice || '';
          sliceIn.title = 'Optional spectral rank slice start:end';
          sliceIn.addEventListener('input', () => { cond.rank_slice = sliceIn.value; });

          row.append(adSel, scaleIn, sliceIn);
        } else {
          row.append(el('span', 'hint', 'Unadapted base model'));
        }

        const rmBtn = el('button', 'quiet', '×');
        rmBtn.type = 'button';
        rmBtn.disabled = dState.triadConditions.length <= 2;
        rmBtn.setAttribute('aria-label', `Remove condition C${idx}`);
        rmBtn.addEventListener('click', () => {
          if (dState.triadConditions.length <= 2) return;
          dState.triadConditions.splice(idx, 1);
          renderTriadConditionsList();
        });
        row.append(rmBtn);
        box.append(row);
      });
      syncBusy();
    }

    async function runTriad() {
      let prompt;
      let anchor;
      let conditions;
      let layers;
      let tokenPosition;
      try {
        prompt = ($('compare-prompt')?.value || '').trim();
        if (!prompt) throw new Error('Enter a prompt in Side-by-Side Diff first.');
        const anchorKind = $('triad-anchor-kind')?.value || 'base';
        if (anchorKind === 'adapter') {
          const aid = $('triad-anchor-adapter')?.value;
          if (!aid) throw new Error('Select an anchor adapter.');
          anchor = { kind: 'adapter', adapter_id: aid, scale: 1.0 };
        } else {
          anchor = { kind: 'base' };
        }
        if (dState.triadConditions.length < 2 || dState.triadConditions.length > 7) {
          throw new Error('Triad requires between 2 and 7 compared conditions.');
        }
        conditions = dState.triadConditions.map((c, idx) => {
          if (c.kind === 'base') return { kind: 'base' };
          if (!c.adapter_id) throw new Error(`Condition C${idx}: select a loaded LoRA adapter.`);
          const sc = Number(c.scale);
          if (!Number.isFinite(sc)) throw new Error(`Condition C${idx}: scale must be finite.`);
          const out = { kind: 'adapter', adapter_id: c.adapter_id, scale: sc };
          const slice = ctx.parseRankSlice(c.rank_slice, `Condition C${idx} rank_slice`);
          if (slice) out.rank_slice = slice;
          return out;
        });
        layers = parseLayersInput($('triad-layers')?.value);
        tokenPosition = parseOptionalIndex($('triad-pos')?.value, 'Token position');
      } catch (err) {
        setBanner('triad-status', err.message || String(err), true);
        return;
      }

      const site = $('triad-site')?.value || 'block';
      const body = { prompt, anchor, conditions, layers, sites: [site] };
      if (tokenPosition !== undefined) body.token_position = tokenPosition;

      setBanner('triad-status', `Running ${conditions.length + 1}-condition triad geometry & 3D SVD trajectory…`);
      try {
        await ctx.runExclusive('Running Triad Geometry…', async () => {
          const res = await ctx.api('compare/triad', body);
          dState.triadResult = res;
          dState.triadPairKey = '0->1';
          setBanner('triad-status', '');
          renderTriad();
        });
      } catch (err) {
        setBanner('triad-status', `Triad analysis failed: ${err.message || err}`, true);
      } finally {
        syncBusy();
      }
    }

    function triadCondShort(res, idx) {
      if (idx === null || idx === undefined) return `Anchor (${ctx.conditionSummaryLabel(res.anchor, 'Anchor')})`;
      return `C${idx}: ${ctx.conditionSummaryLabel(res.conditions?.[idx], `C${idx}`)}`;
    }

    function renderTriad() {
      const res = dState.triadResult;
      const box = $('triad-results');
      if (!box) return;
      if (!res || !Array.isArray(res.geometry) || !res.geometry.length) {
        box.hidden = true;
        return;
      }
      box.hidden = false;

      const ctrlBar = $('triad-controls-bar');
      if (ctrlBar) {
        ctrlBar.replaceChildren();
        ctrlBar.append(
          el('span', 'mlg-pill', `Anchor: ${ctx.conditionSummaryLabel(res.anchor, 'Anchor')}`),
          el('span', 'mlg-pill', `pos: p${res.token_position} · site: ${(res.sites || ['block']).join(', ')}`),
        );
        appendControlsPills(ctrlBar, res.controls, res.vram_bytes);
      }

      const caveat = $('triad-caveat');
      if (caveat) {
        caveat.replaceChildren();
        caveat.append(
          el('strong', '', 'Triad Geometry Scope: '),
          document.createTextNode(res.note || 'orthogonal_drift_frac is strictly the residual fraction of student drift orthogonal to the selected teacher-drift vector; null denominators render as "—".'),
        );
      }

      // Output divergence cards
      const outGrid = $('triad-outputs-grid');
      if (outGrid) {
        outGrid.replaceChildren();
        const aOut = res.anchor_output || {};
        const aCard = el('div', 'triad-out-card anchor');
        aCard.append(
          el('div', 'triad-out-head', 'Anchor'),
          el('div', 'triad-out-name', ctx.conditionSummaryLabel(res.anchor, 'Anchor')),
          el('div', 'triad-out-meta', `Top: ${visibleToken(aOut.top_token?.text)} (${fmtPct(aOut.top_token?.prob)}) · H=${fmtNum(aOut.entropy, 3)}`),
        );
        outGrid.append(aCard);

        (res.outputs || []).forEach((o, idx) => {
          const card = el('div', 'triad-out-card');
          card.style.borderLeftColor = PALETTE[idx % PALETTE.length];
          card.append(
            el('div', 'triad-out-head', `Condition C${idx}`),
            el('div', 'triad-out-name', ctx.conditionSummaryLabel(res.conditions?.[idx], `C${idx}`)),
            el('div', 'triad-out-meta', `Top: ${visibleToken(o.top_token?.text)} (${fmtPct(o.top_token?.prob)}) · H=${fmtNum(o.entropy, 3)}`),
            el('div', 'triad-out-meta', `JS=${fmtNum(o.js_divergence, 4)} · TV=${fmtNum(o.total_variation, 4)} · KL=${fmtNum(o.kl_anchor_to_condition, 4)}`),
          );
          outGrid.append(card);
        });
      }

      // Pair dropdown
      const pairSel = $('triad-pair-select');
      if (pairSel) {
        pairSel.replaceChildren();
        const firstPairs = res.geometry[0]?.pairs || [];
        for (const p of firstPairs) {
          const key = `${p.teacher}->${p.student}`;
          const opt = document.createElement('option');
          opt.value = key;
          opt.textContent = `Teacher ${triadCondShort(res, p.teacher)}  →  Student ${triadCondShort(res, p.student)}`;
          pairSel.append(opt);
        }
        if (Array.from(pairSel.options).some((o) => o.value === dState.triadPairKey)) {
          pairSel.value = dState.triadPairKey;
        } else if (pairSel.options.length) {
          dState.triadPairKey = pairSel.options[0].value;
          pairSel.value = dState.triadPairKey;
        }
      }

      renderTriadTrajectory(res);
      renderTriadPairGeometry(res);
      syncBusy();
    }

    function disposeTriadThree() {
      if (!dState.triadThree) return;
      const t = dState.triadThree;
      if (t.raf) cancelAnimationFrame(t.raf);
      if (t.ro) t.ro.disconnect();
      if (t.controls) t.controls.dispose();
      if (t.renderer) t.renderer.dispose();
      dState.triadThree = null;
    }

    function renderTriadTrajectory(res) {
      const isDrift = dState.triadSource === 'drift';
      const arr = isDrift ? res.drift_trajectory_3d : res.trajectory_3d;
      const traj = Array.isArray(arr) && arr.length ? arr[0] : null;
      const canvasWrap = $('triad-3d-canvas');
      const svgWrap = $('triad-2d-svg');
      const legend = $('triad-traj-legend');
      const varEl = $('triad-traj-variance');
      const planeWrap = $('triad-plane-wrap');

      $('triad-src-drift')?.setAttribute('aria-pressed', String(isDrift));
      $('triad-src-hidden')?.setAttribute('aria-pressed', String(!isDrift));
      $('triad-mode-3d')?.setAttribute('aria-pressed', String(dState.triadRenderMode === '3d'));
      $('triad-mode-2d')?.setAttribute('aria-pressed', String(dState.triadRenderMode === '2d'));
      if (planeWrap) planeWrap.hidden = dState.triadRenderMode !== '2d';

      if (legend) {
        legend.replaceChildren();
        if (!isDrift) {
          const item = el('span', 'compare-curve-key');
          const sw = el('span', 'compare-curve-swatch');
          sw.style.background = '#1a1a19';
          item.append(sw, document.createTextNode('Anchor'));
          legend.append(item);
        }
        (res.conditions || []).forEach((_, idx) => {
          const item = el('span', 'compare-curve-key');
          const sw = el('span', 'compare-curve-swatch');
          sw.style.background = PALETTE[idx % PALETTE.length];
          item.append(sw, document.createTextNode(triadCondShort(res, idx)));
          legend.append(item);
        });
      }

      if (varEl && traj) {
        const sv = (traj.singular_values || []).map((v) => fmtNum(v, 3)).join(', ');
        const ev = Array.isArray(traj.explained_variance)
          ? traj.explained_variance.map((v, i) => `PC${i + 1}: ${(v * 100).toFixed(1)}%`).join(' · ')
          : '— (zero variance)';
        varEl.textContent = `SVD singular values: [${sv}] · Explained variance: ${ev} · Larger markers = deeper layers`;
      }

      if (!traj || !Array.isArray(traj.points) || !traj.points.length) {
        disposeTriadThree();
        if (canvasWrap) { canvasWrap.hidden = true; canvasWrap.replaceChildren(); }
        if (svgWrap) { svgWrap.hidden = false; svgWrap.replaceChildren(el('p', 'hint', 'No trajectory points returned.')); }
        return;
      }

      if (dState.triadRenderMode === '3d' && global.THREE) {
        if (canvasWrap) canvasWrap.hidden = false;
        if (svgWrap) svgWrap.hidden = true;
        const ok = renderTriadThree(canvasWrap, traj);
        if (ok) return;
        // Graceful fallback to 2D SVG if WebGL context is unavailable (e.g. headless CPU Chrome)
        dState.triadRenderMode = '2d';
        $('triad-mode-3d')?.setAttribute('aria-pressed', 'false');
        $('triad-mode-2d')?.setAttribute('aria-pressed', 'true');
        if (planeWrap) planeWrap.hidden = false;
      }

      disposeTriadThree();
      if (canvasWrap) { canvasWrap.hidden = true; canvasWrap.replaceChildren(); }
      if (svgWrap) {
        svgWrap.hidden = false;
        renderTriad2DSvg(svgWrap, traj, res);
      }
    }

    function renderTriadThree(container, traj) {
      disposeTriadThree();
      container.replaceChildren();
      const THREE = global.THREE;
      if (!THREE) return false;

      let renderer;
      try {
        renderer = new THREE.WebGLRenderer({ antialias: true, alpha: false });
      } catch (_err) {
        return false;
      }
      const w = Math.max(360, container.clientWidth || 680);
      const h = 320;
      renderer.setPixelRatio(Math.min(2, global.devicePixelRatio || 1));
      renderer.setSize(w, h);
      renderer.setClearColor(0xfcfcfb, 1);
      container.append(renderer.domElement);

      const scene = new THREE.Scene();
      const camera = new THREE.PerspectiveCamera(42, w / h, 0.05, 500);
      camera.position.set(2.4, 1.9, 2.7);

      const controls = typeof THREE.OrbitControls === 'function'
        ? new THREE.OrbitControls(camera, renderer.domElement) : null;
      if (controls) {
        controls.enableDamping = true;
        controls.dampingFactor = 0.08;
      }

      // Normalize coordinates to [-1, 1] box for clean orbit framing
      const pts = traj.points;
      let maxCoord = 1e-6;
      for (const p of pts) {
        maxCoord = Math.max(maxCoord, Math.abs(p.x), Math.abs(p.y), Math.abs(p.z));
      }
      const scale = 1.0 / maxCoord;

      // Subtle reference grid and axes
      const grid = new THREE.GridHelper(2.2, 8, 0xc8c6be, 0xe5e3db);
      grid.position.y = -1.05;
      scene.add(grid);
      scene.add(new THREE.AxesHelper(1.15));

      // Group points by condition
      const byCond = new Map();
      for (const p of pts) {
        const key = p.condition === null ? 'anchor' : String(p.condition);
        if (!byCond.has(key)) byCond.set(key, []);
        byCond.get(key).push(p);
      }

      const sphereGeo = new THREE.SphereGeometry(0.032, 12, 12);
      const endGeo = new THREE.SphereGeometry(0.058, 16, 16);

      for (const [key, list] of byCond.entries()) {
        list.sort((a, b) => a.layer - b.layer);
        const colorHex = key === 'anchor' ? '#1a1a19' : PALETTE[Number(key) % PALETTE.length];
        const color = new THREE.Color(colorHex);
        const verts = list.map((p) => new THREE.Vector3(p.x * scale, p.y * scale, p.z * scale));

        if (verts.length > 1) {
          const lineGeo = new THREE.BufferGeometry().setFromPoints(verts);
          const lineMat = new THREE.LineBasicMaterial({ color });
          scene.add(new THREE.Line(lineGeo, lineMat));
        }

        const dotMat = new THREE.MeshBasicMaterial({ color });
        verts.forEach((v, idx) => {
          const isLast = idx === verts.length - 1;
          const mesh = new THREE.Mesh(isLast ? endGeo : sphereGeo, dotMat);
          mesh.position.copy(v);
          scene.add(mesh);
        });
      }

      const ctx3d = { renderer, scene, camera, controls, raf: 0, ro: null };
      const animate = () => {
        ctx3d.raf = requestAnimationFrame(animate);
        if (controls) controls.update();
        renderer.render(scene, camera);
      };
      animate();

      if (typeof ResizeObserver === 'function') {
        ctx3d.ro = new ResizeObserver(() => {
          const nw = Math.max(300, container.clientWidth || 680);
          camera.aspect = nw / h;
          camera.updateProjectionMatrix();
          renderer.setSize(nw, h);
        });
        ctx3d.ro.observe(container);
      }

      dState.triadThree = ctx3d;
      return true;
    }

    function renderTriad2DSvg(container, traj, res) {
      container.replaceChildren();
      const plane = dState.triadPlane || 'xy';
      const [axA, axB] = plane === 'xz' ? ['x', 'z'] : plane === 'yz' ? ['y', 'z'] : ['x', 'y'];
      const [lblA, lblB] = plane === 'xz' ? ['PC1', 'PC3'] : plane === 'yz' ? ['PC2', 'PC3'] : ['PC1', 'PC2'];

      const pts = traj.points;
      let minA = 0; let maxA = 0; let minB = 0; let maxB = 0;
      for (const p of pts) {
        minA = Math.min(minA, p[axA]); maxA = Math.max(maxA, p[axA]);
        minB = Math.min(minB, p[axB]); maxB = Math.max(maxB, p[axB]);
      }
      const spanA = Math.max(1e-6, maxA - minA);
      const spanB = Math.max(1e-6, maxB - minB);

      const W = 720;
      const H = 300;
      const pad = { top: 20, right: 24, bottom: 34, left: 56 };
      const plotW = W - pad.left - pad.right;
      const plotH = H - pad.top - pad.bottom;

      const xFor = (v) => pad.left + ((v - minA) / spanA) * plotW;
      const yFor = (v) => pad.top + plotH - ((v - minB) / spanB) * plotH;

      const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `2D SVD trajectory (${lblA} vs ${lblB})` });

      // Origin crosshair
      if (minA <= 0 && maxA >= 0) {
        svg.append(svgEl('line', { x1: xFor(0), y1: pad.top, x2: xFor(0), y2: H - pad.bottom, stroke: '#d6d4cc', 'stroke-width': 1, 'stroke-dasharray': '3 3' }));
      }
      if (minB <= 0 && maxB >= 0) {
        svg.append(svgEl('line', { x1: pad.left, y1: yFor(0), x2: W - pad.right, y2: yFor(0), stroke: '#d6d4cc', 'stroke-width': 1, 'stroke-dasharray': '3 3' }));
      }
      svg.append(svgEl('rect', { x: pad.left, y: pad.top, width: plotW, height: plotH, fill: 'none', stroke: '#e2e0d8', 'stroke-width': 1 }));

      const xAxisLbl = svgEl('text', { x: pad.left + plotW / 2, y: H - 8, 'text-anchor': 'middle', fill: '#6b6a66', 'font-size': 10.5, 'font-family': 'var(--mono)' });
      xAxisLbl.textContent = `${lblA} (${fmtNum(minA, 3)} … ${fmtNum(maxA, 3)})`;
      svg.append(xAxisLbl);

      const yAxisLbl = svgEl('text', { x: 14, y: pad.top + plotH / 2, 'text-anchor': 'middle', fill: '#6b6a66', 'font-size': 10.5, 'font-family': 'var(--mono)', transform: `rotate(-90 14 ${pad.top + plotH / 2})` });
      yAxisLbl.textContent = lblB;
      svg.append(yAxisLbl);

      const byCond = new Map();
      for (const p of pts) {
        const key = p.condition === null ? 'anchor' : String(p.condition);
        if (!byCond.has(key)) byCond.set(key, []);
        byCond.get(key).push(p);
      }

      for (const [key, list] of byCond.entries()) {
        list.sort((a, b) => a.layer - b.layer);
        const color = key === 'anchor' ? '#1a1a19' : PALETTE[Number(key) % PALETTE.length];
        if (list.length > 1) {
          svg.append(svgEl('polyline', {
            fill: 'none', stroke: color, 'stroke-width': 2,
            points: list.map((p) => `${xFor(p[axA]).toFixed(1)},${yFor(p[axB]).toFixed(1)}`).join(' '),
          }));
        }
        list.forEach((p, idx) => {
          const isEnd = idx === list.length - 1;
          const r = isEnd ? 5.2 : 2.8 + (idx / Math.max(1, list.length - 1)) * 1.5;
          const c = svgEl('circle', {
            cx: xFor(p[axA]).toFixed(1), cy: yFor(p[axB]).toFixed(1),
            r: r.toFixed(1), fill: isEnd ? '#ffffff' : color, stroke: color, 'stroke-width': isEnd ? 2.4 : 1,
          });
          const title = svgEl('title', {});
          const who = key === 'anchor' ? 'Anchor' : triadCondShort(res, Number(key));
          title.textContent = `${who} · L${p.layer}\nPC1=${fmtNum(p.x, 4)}, PC2=${fmtNum(p.y, 4)}, PC3=${fmtNum(p.z, 4)}`;
          c.append(title);
          svg.append(c);
        });
      }
      container.append(svg);
    }

    function renderTriadPairGeometry(res) {
      const legend = $('triad-geom-legend');
      const svgBox = $('triad-geom-svg');
      const tbody = $('triad-geom-tbody');
      if (!svgBox || !tbody) return;
      svgBox.replaceChildren();
      tbody.replaceChildren();
      if (legend) legend.replaceChildren();

      const [tIdx, sIdx] = (dState.triadPairKey || '0->1').split('->').map(Number);
      const rows = res.geometry.map((g) => {
        const pair = (g.pairs || []).find((p) => p.teacher === tIdx && p.student === sIdx) || null;
        const tCond = (g.conditions || []).find((c) => c.index === tIdx) || null;
        const sCond = (g.conditions || []).find((c) => c.index === sIdx) || null;
        return { layer: g.layer, pair, tCond, sCond };
      }).sort((a, b) => a.layer - b.layer);

      const series = [
        { key: 'alignment_cosine', label: 'Alignment cosine cos(Δh_T, Δh_S)', color: '#2a78d6' },
        { key: 'transfer_ratio', label: 'Transfer ratio ⟨Δh_S, Δh_T⟩ / ‖Δh_T‖²', color: '#1baf7a' },
        { key: 'orthogonal_drift_frac', label: 'Residual orthogonal to teacher drift', color: '#eb6834' },
      ];

      if (legend) {
        for (const s of series) {
          const item = el('span', 'compare-curve-key');
          const sw = el('span', 'compare-curve-swatch');
          sw.style.background = s.color;
          item.append(sw, document.createTextNode(s.label));
          legend.append(item);
        }
      }

      let minY = -1;
      let maxY = 1;
      for (const r of rows) {
        for (const s of series) {
          const v = r.pair?.[s.key];
          if (typeof v === 'number' && Number.isFinite(v)) {
            minY = Math.min(minY, v);
            maxY = Math.max(maxY, v);
          }
        }
      }
      if (maxY - minY < 1e-6) { minY = -1; maxY = 1; }

      const W = 740;
      const H = 220;
      const pad = { top: 18, right: 20, bottom: 32, left: 56 };
      const plotW = W - pad.left - pad.right;
      const plotH = H - pad.top - pad.bottom;
      const xFor = (idx) => (rows.length <= 1 ? pad.left + plotW / 2 : pad.left + (idx / (rows.length - 1)) * plotW);
      const yFor = (val) => pad.top + plotH - ((val - minY) / (maxY - minY)) * plotH;

      const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Triad pairwise geometry across layers' });

      for (let i = 0; i <= 4; i++) {
        const val = minY + ((maxY - minY) * i) / 4;
        const y = yFor(val);
        svg.append(svgEl('line', { x1: pad.left, y1: y, x2: W - pad.right, y2: y, stroke: '#e2e0d8', 'stroke-width': 1, 'stroke-dasharray': '3 3' }));
        const t = svgEl('text', { x: pad.left - 8, y: y + 3.5, 'text-anchor': 'end', fill: '#6b6a66', 'font-size': 10, 'font-family': 'var(--mono)' });
        t.textContent = fmtNum(val, 3);
        svg.append(t);
      }
      const y0 = yFor(0);
      svg.append(svgEl('line', { x1: pad.left, y1: y0, x2: W - pad.right, y2: y0, stroke: '#6b6a66', 'stroke-width': 1.1 }));

      const step = Math.max(1, Math.ceil(rows.length / 12));
      rows.forEach((r, idx) => {
        if (idx % step === 0 || idx === rows.length - 1) {
          const tx = svgEl('text', { x: xFor(idx), y: H - 10, 'text-anchor': 'middle', fill: '#6b6a66', 'font-size': 10, 'font-family': 'var(--mono)' });
          tx.textContent = `L${r.layer}`;
          svg.append(tx);
        }
      });

      for (const s of series) {
        const pts = [];
        rows.forEach((r, idx) => {
          const v = r.pair?.[s.key];
          if (typeof v === 'number' && Number.isFinite(v)) {
            pts.push({ layer: r.layer, x: xFor(idx), y: yFor(v), val: v });
          }
        });
        if (pts.length > 1) {
          svg.append(svgEl('polyline', {
            fill: 'none', stroke: s.color, 'stroke-width': 2,
            points: pts.map((p) => `${p.x.toFixed(1)},${p.y.toFixed(1)}`).join(' '),
          }));
        }
        for (const pt of pts) {
          const c = svgEl('circle', { cx: pt.x.toFixed(1), cy: pt.y.toFixed(1), r: 3.1, fill: s.color });
          const title = svgEl('title', {});
          title.textContent = `Layer ${pt.layer} · ${s.label}: ${fmtNum(pt.val, 5)}`;
          c.append(title);
          svg.append(c);
        }
      }
      svgBox.append(svg);

      // Table
      for (const r of rows) {
        const tr = document.createElement('tr');
        cell(tr, `L${r.layer}`);
        cell(tr, fmtNum(r.tCond?.l2_from_anchor, 4));
        cell(tr, fmtNum(r.sCond?.l2_from_anchor, 4));
        const p = r.pair || {};
        cell(tr, p.alignment_cosine === null || p.alignment_cosine === undefined ? '—' : fmtSigned(p.alignment_cosine, 4));
        cell(tr, p.transfer_ratio === null || p.transfer_ratio === undefined ? '—' : fmtSigned(p.transfer_ratio, 4));
        cell(tr, p.orthogonal_drift_frac === null || p.orthogonal_drift_frac === undefined ? '—' : fmtNum(p.orthogonal_drift_frac, 4));
        tbody.append(tr);
      }
    }

    /* ====================================================================
       5. MULTI-ADAPTER ALGEBRAIC SUPERPOSITION & LINEAR INTERFERENCE (#34)
       ==================================================================== */

    function syncSuperposAdapters() {
      const adapters = ctx.getState().adaptersState.adapters || [];
      if (!adapters.length) {
        dState.superposTerms = [];
      } else if (dState.superposTerms.length < 2) {
        const first = adapters[0].adapter_id;
        const second = (adapters[1] || adapters[0]).adapter_id;
        dState.superposTerms = [
          { adapter_id: first, scale: 1.0, rank_slice: '' },
          { adapter_id: second, scale: -1.0, rank_slice: '' },
        ];
      } else {
        dState.superposTerms.forEach((term, idx) => {
          if (!adapters.some((a) => a.adapter_id === term.adapter_id)) {
            term.adapter_id = adapters[idx % adapters.length].adapter_id;
          }
        });
      }
      renderSuperposPresets();
      renderSuperposTerms();
      syncBusy();
    }

    function renderSuperposPresets() {
      const bar = $('superpos-presets-bar');
      if (!bar) return;
      bar.replaceChildren();
      const adapters = ctx.getState().adaptersState.adapters || [];
      if (!adapters.length) {
        bar.hidden = true;
        return;
      }
      bar.hidden = false;
      bar.append(el('span', 'compare-recipes-label', 'Quick recipes:'));
      const a = adapters[0];
      const b = adapters[1] || null;

      const addPreset = (label, title, terms) => {
        const btn = el('button', 'compare-recipe-btn', label);
        btn.type = 'button';
        btn.title = title;
        btn.addEventListener('click', () => {
          dState.superposTerms = terms.map((t) => ({ ...t }));
          renderSuperposTerms();
        });
        bar.append(btn);
      };

      if (b) {
        addPreset(
          `${a.label || a.adapter_id} − ${b.label || b.adapter_id}`,
          'Signed cancellation recipe: +1·A − 1·B',
          [{ adapter_id: a.adapter_id, scale: 1.0, rank_slice: '' },
           { adapter_id: b.adapter_id, scale: -1.0, rank_slice: '' }],
        );
        addPreset(
          `${a.label || a.adapter_id} + ${b.label || b.adapter_id}`,
          'Additive composition: +1·A + 1·B',
          [{ adapter_id: a.adapter_id, scale: 1.0, rank_slice: '' },
           { adapter_id: b.adapter_id, scale: 1.0, rank_slice: '' }],
        );
        addPreset(
          `0.5·${a.label || a.adapter_id} + 0.5·${b.label || b.adapter_id}`,
          'Equal midpoint interpolation in LoRA weight space',
          [{ adapter_id: a.adapter_id, scale: 0.5, rank_slice: '' },
           { adapter_id: b.adapter_id, scale: 0.5, rank_slice: '' }],
        );
      }
      addPreset(
        `Antipodal check: ${a.label || a.adapter_id} − ${a.label || a.adapter_id}`,
        'Exact weight-space cancellation sanity check (+1·A − 1·A = 0)',
        [{ adapter_id: a.adapter_id, scale: 1.0, rank_slice: '' },
         { adapter_id: a.adapter_id, scale: -1.0, rank_slice: '' }],
      );
    }

    function renderSuperposTerms() {
      const list = $('superpos-terms-list');
      if (!list) return;
      list.replaceChildren();
      const adapters = ctx.getState().adaptersState.adapters || [];
      if (!adapters.length) {
        list.append(el('p', 'hint', 'Load one or more LoRA adapters to run superposition diagnostics.'));
        return;
      }
      dState.superposTerms.forEach((term, idx) => {
        const row = el('div', 'triad-cond-row');
        const sel = document.createElement('select');
        sel.setAttribute('aria-label', `Superposition term ${idx + 1} adapter`);
        for (const a of adapters) {
          const opt = document.createElement('option');
          opt.value = a.adapter_id;
          opt.textContent = `${a.label || a.adapter_id} (r=${a.rank ?? '?'})`;
          sel.append(opt);
        }
        sel.value = term.adapter_id;
        sel.addEventListener('change', () => { term.adapter_id = sel.value; });

        const scaleInput = document.createElement('input');
        scaleInput.type = 'number';
        scaleInput.step = '0.1';
        scaleInput.min = '-100';
        scaleInput.max = '100';
        scaleInput.value = String(term.scale ?? 1.0);
        scaleInput.title = 'Signed scalar weight (alpha)';
        scaleInput.setAttribute('aria-label', `Superposition term ${idx + 1} scale`);
        scaleInput.addEventListener('input', () => { term.scale = Number(scaleInput.value); });

        const sliceInput = document.createElement('input');
        sliceInput.type = 'text';
        sliceInput.placeholder = 'rank slice (opt, e.g. 0:4)';
        sliceInput.value = term.rank_slice || '';
        sliceInput.setAttribute('aria-label', `Superposition term ${idx + 1} rank slice`);
        sliceInput.addEventListener('input', () => { term.rank_slice = sliceInput.value; });

        const rmBtn = el('button', 'quiet', '×');
        rmBtn.type = 'button';
        rmBtn.disabled = dState.superposTerms.length <= 2;
        rmBtn.addEventListener('click', () => {
          if (dState.superposTerms.length > 2) {
            dState.superposTerms.splice(idx, 1);
            renderSuperposTerms();
            syncBusy();
          }
        });
        row.append(sel, scaleInput, sliceInput, rmBtn);
        list.append(row);
      });
    }

    async function runSuperposition() {
      const prompt = ($('compare-prompt')?.value || '').trim();
      if (!prompt) {
        setBanner('superpos-status', 'Enter a shared prompt in the Side-by-Side Diff setup panel first.', true);
        return;
      }
      let body;
      try {
        if (dState.superposTerms.length < 2) {
          throw new Error('Add at least 2 adapter terms to run superposition diagnostics.');
        }
        const adapters = dState.superposTerms.map((t, idx) => {
          if (!t.adapter_id) throw new Error(`Term ${idx + 1}: select a loaded adapter.`);
          const scale = Number(t.scale);
          if (!Number.isFinite(scale)) throw new Error(`Term ${idx + 1}: scale must be finite.`);
          const out = { adapter_id: t.adapter_id, scale };
          const slice = ctx.parseRankSlice(t.rank_slice || '', `Term ${idx + 1} rank slice`);
          if (slice) out.rank_slice = slice;
          return out;
        });
        const layers = parseLayersInput($('superpos-layers')?.value || 'all');
        const sites = Array.from(document.querySelectorAll('#superpos-sites input:checked'), (n) => n.value);
        if (!sites.length) throw new Error('Select at least one site (attention, mlp, or block).');
        const token_position = parseOptionalIndex($('superpos-pos')?.value, 'Token position');
        body = { prompt, adapters, layers, sites };
        if (token_position !== undefined) body.token_position = token_position;
      } catch (err) {
        setBanner('superpos-status', err.message || String(err), true);
        return;
      }

      setBanner('superpos-status', 'Running base, unit & scaled constituents, and composed multi-adapter recipe…');
      try {
        await ctx.runExclusive('Running multi-adapter superposition diagnostics…', async () => {
          const res = await ctx.api('compare/superposition', body);
          dState.superposResult = res;
          setBanner('superpos-status', '');
          renderSuperposition(res);
          syncBusy();
        });
      } catch (err) {
        setBanner('superpos-status', `Superposition failed: ${err.message || err}`, true);
      }
    }

    function renderSuperposition(res) {
      const box = $('superpos-results');
      if (!box) return;
      box.hidden = false;

      const bar = $('superpos-controls-bar');
      if (bar) {
        bar.replaceChildren();
        bar.append(el('span', 'mlg-pill cond-b', `Recipe: ${res.recipe_label || '—'}`));
        bar.append(el('span', 'mlg-pill', `Forwards: ${res.forward_count ?? '—'}`));
        if (res.model_dtype) {
          bar.append(el('span', 'mlg-pill', `Dtype: ${res.model_dtype}`));
        }
        appendControlsPills(bar, res.controls, res.vram_bytes);
        if (res.controls?.adapter_weights_unchanged !== undefined) {
          bar.append(el('span', `mlg-pill ${res.controls.adapter_weights_unchanged ? 'ok' : 'err'}`,
            res.controls.adapter_weights_unchanged ? 'Adapter weights unchanged' : 'ADAPTER WEIGHTS MUTATED'));
        }
      }

      const caveat = $('superpos-caveat');
      if (caveat) caveat.textContent = res.note || '';

      const kpis = $('superpos-logit-kpis');
      const ls = res.logit_superposition || {};
      if (kpis) {
        kpis.replaceChildren();
        const addKpi = (label, val, title) => {
          const card = el('div', 'compare-stat-chip');
          if (title) card.title = title;
          card.append(el('span', 'k', label), el('span', 'v', val));
          kpis.append(card);
        };
        const rGuide = ls.logit_rounding_scale_l2 !== undefined
          ? `Rounding guide eps(${ls.logit_dtype || res.model_dtype || '?'}) × ‖z_base‖ ≈ ${fmtNum(ls.logit_rounding_scale_l2, 4)}`
          : '';
        addKpi(
          'Logit total non-add ‖r‖',
          `${fmtNum(ls.logit_non_additivity_l2, 4)}${ls.logit_non_additivity_near_rounding_floor ? ' (near floor)' : ''}`,
          rGuide,
        );
        addKpi(
          'Logit scale NL ‖s‖',
          `${fmtNum(ls.logit_scale_nonlinearity_l2, 4)}${ls.logit_scale_nonlinearity_near_rounding_floor ? ' (near floor)' : ''}`,
          'Single-adapter scale nonlinearity ∑[Δz(αᵢAᵢ) − αᵢΔz(Aᵢ)]',
        );
        addKpi(
          'Logit interaction ‖I‖',
          `${fmtNum(ls.logit_interaction_l2, 4)}${ls.logit_interaction_near_rounding_floor ? ' (near floor)' : ''}`,
          `Cross-adapter interaction Δz(combined) − ∑Δz(αᵢAᵢ). ${rGuide}`,
        );
        addKpi('Inter / ∑Δz(αA)', fmtNum(ls.logit_interaction_norm_by_scaled_sum, 4));
        addKpi('KL(linear ‖ comb)', fmtNum(ls.kl_linear_to_combined, 4));
        addKpi('KL(scaled ∑ ‖ comb)', fmtNum(ls.kl_scaled_sum_to_combined, 4));
        addKpi('JS(scaled ∑, comb)', fmtNum(ls.js_scaled_sum_vs_combined, 4));
        addKpi('Logit cos(actual, lin)', fmtNum(ls.logit_cosine_actual_vs_linear, 4));
      }

      const tbody = $('superpos-layer-tbody');
      if (tbody) {
        tbody.replaceChildren();
        for (const row of (res.layer_site_metrics || [])) {
          const tr = document.createElement('tr');
          cell(tr, `L${row.layer}`, 'mono');
          cell(tr, row.site, 'mono');
          cell(tr, fmtNum(row.combined_delta_l2, 4), 'mono');
          cell(tr, fmtNum(row.non_additivity_l2, 4), 'mono');
          cell(tr, fmtNum(row.scale_nonlinearity_l2, 4), 'mono');
          cell(tr, fmtNum(row.interaction_l2, 4), 'mono');
          cell(tr, fmtNum(row.non_additivity_norm_by_linear, 4), 'mono');
          cell(tr, fmtNum(row.interaction_norm_by_scaled_sum, 4), 'mono');
          cell(tr, fmtNum(row.cancellation_ratio, 4), 'mono');
          cell(tr, fmtNum(row.cosine_actual_vs_linear, 4), 'mono');
          const nearFloor = row.non_additivity_near_rounding_floor || row.interaction_near_rounding_floor;
          const floorText = row.rounding_scale_l2 === undefined
            ? '—'
            : `${fmtNum(row.rounding_scale_l2, 4)}${nearFloor ? ' · near floor' : ''}`;
          const floorTd = cell(tr, floorText, 'mono');
          if (row.rounding_scale_l2 !== undefined) {
            floorTd.title = `dtype=${row.activation_dtype || res.model_dtype || '?'}, ‖h_base‖=${fmtNum(row.base_norm_l2, 4)}, rough guide eps×‖h_base‖=${fmtNum(row.rounding_scale_l2, 5)}`;
          }
          tbody.append(tr);
        }
      }

      const tokBody = $('superpos-tokens-tbody');
      if (tokBody) {
        tokBody.replaceChildren();
        for (const row of (ls.top_non_additivity_tokens || [])) {
          const tr = document.createElement('tr');
          cell(tr, `${visibleToken(row.text)} · #${row.token_id}`, 'mono');
          cell(tr, fmtPct(row.base_prob), 'mono');
          cell(tr, fmtPct(row.linear_prob), 'mono');
          cell(tr, fmtPct(row.combined_prob), 'mono');
          cell(tr, fmtPct(row.delta_prob_from_linear, true), 'mono');
          cell(tr, fmtNum(row.linear_logit, 4), 'mono');
          cell(tr, fmtNum(row.combined_logit, 4), 'mono');
          cell(tr, fmtSigned(row.delta_logit_from_linear, 4), 'mono');
          cell(tr, `${row.linear_rank} → ${row.combined_rank}`, 'mono');
          tokBody.append(tr);
        }
      }
    }

    /* ====================================================================
       EVENT WIRING
       ==================================================================== */

    function bindEvents() {
      // 1. Diff Logit Lens
      $('dlens-run-btn')?.addEventListener('click', () => runDiffLens());
      $('dlens-pin-add')?.addEventListener('click', () => {
        const text = ($('dlens-pin-input')?.value || '').trim();
        if (!text) return;
        runDiffLens(text);
      });
      $('dlens-pin-input')?.addEventListener('keydown', (e) => {
        if (e.key === 'Enter') {
          e.preventDefault();
          const text = ($('dlens-pin-input')?.value || '').trim();
          if (text) runDiffLens(text);
        }
      });
      $('dlens-export-btn')?.addEventListener('click', () => {
        if (dState.lensResult) downloadJson(dState.lensResult, `looking-glass-diff-lens-${Date.now()}.json`);
      });
      for (const [mode, id] of [['div', 'dlens-curve-div'], ['ent', 'dlens-curve-ent']]) {
        $(id)?.addEventListener('click', () => {
          dState.lensCurveMode = mode;
          $('dlens-curve-div')?.setAttribute('aria-pressed', String(mode === 'div'));
          $('dlens-curve-ent')?.setAttribute('aria-pressed', String(mode === 'ent'));
          if (dState.lensResult) renderDiffLensCurve(dState.lensResult);
        });
      }
      for (const [axis, id] of [['prob', 'dlens-pin-axis-prob'], ['rank', 'dlens-pin-axis-rank']]) {
        $(id)?.addEventListener('click', () => {
          dState.lensPinAxis = axis;
          $('dlens-pin-axis-prob')?.setAttribute('aria-pressed', String(axis === 'prob'));
          $('dlens-pin-axis-rank')?.setAttribute('aria-pressed', String(axis === 'rank'));
          if (dState.lensResult) renderPinnedTrajectories(dState.lensResult);
        });
      }
      $('dlens-layer-select')?.addEventListener('change', () => {
        dState.lensSelectedLayer = Number($('dlens-layer-select').value);
        if (dState.lensResult) {
          renderDiffLensCurve(dState.lensResult);
          renderDiffLensLayerDetail(dState.lensResult);
        }
      });

      // 2. Causal Sweep
      $('sweep-run-btn')?.addEventListener('click', () => runCausalSweep(false));
      $('sweep-run-all-btn')?.addEventListener('click', () => runCausalSweep(true));
      $('sweep-export-btn')?.addEventListener('click', () => {
        if (dState.sweepResult) downloadJson(dState.sweepResult, `looking-glass-causal-sweep-${Date.now()}.json`);
      });
      $('sweep-metric')?.addEventListener('change', () => {
        dState.sweepMetric = $('sweep-metric').value || 'js_restoration_pct';
        if (dState.sweepResult) renderCausalSweep();
      });

      // 3. Spectral X-Ray
      $('spectral-run-btn')?.addEventListener('click', () => runSpectralAnalysis());
      $('spectral-export-btn')?.addEventListener('click', () => {
        if (dState.spectralResult) downloadJson(dState.spectralResult, `looking-glass-lora-spectral-${Date.now()}.json`);
      });
      $('spectral-adapter-a')?.addEventListener('change', () => renderAblationPresets());
      $('spectral-metric')?.addEventListener('change', () => {
        dState.spectralMetric = $('spectral-metric').value || 'frobenius_norm';
        if (dState.spectralResult) renderSpectralMatrix(dState.spectralResult);
      });
      $('spectral-ablate-apply')?.addEventListener('click', () => applySpectralAblation(false));
      $('spectral-ablate-run')?.addEventListener('click', () => applySpectralAblation(true));

      // 4. Triad & 3D Trajectory
      $('triad-anchor-kind')?.addEventListener('change', () => {
        const isAd = $('triad-anchor-kind').value === 'adapter';
        if ($('triad-anchor-adapter-wrap')) $('triad-anchor-adapter-wrap').hidden = !isAd;
      });
      $('triad-add-cond')?.addEventListener('click', () => {
        if (dState.triadConditions.length >= 7) return;
        const adapters = ctx.getState().adaptersState.adapters || [];
        if (adapters.length) {
          const pick = adapters[dState.triadConditions.length % adapters.length];
          dState.triadConditions.push({ kind: 'adapter', adapter_id: pick.adapter_id, scale: 1.0, rank_slice: '' });
        } else {
          dState.triadConditions.push({ kind: 'base' });
        }
        renderTriadConditionsList();
      });
      $('triad-run-btn')?.addEventListener('click', () => runTriad());
      $('triad-export-btn')?.addEventListener('click', () => {
        if (dState.triadResult) downloadJson(dState.triadResult, `looking-glass-triad-${Date.now()}.json`);
      });
      $('triad-src-drift')?.addEventListener('click', () => {
        dState.triadSource = 'drift';
        if (dState.triadResult) renderTriadTrajectory(dState.triadResult);
      });
      $('triad-src-hidden')?.addEventListener('click', () => {
        dState.triadSource = 'hidden';
        if (dState.triadResult) renderTriadTrajectory(dState.triadResult);
      });
      $('triad-mode-3d')?.addEventListener('click', () => {
        dState.triadRenderMode = '3d';
        if (dState.triadResult) renderTriadTrajectory(dState.triadResult);
      });
      $('triad-mode-2d')?.addEventListener('click', () => {
        dState.triadRenderMode = '2d';
        if (dState.triadResult) renderTriadTrajectory(dState.triadResult);
      });
      $('triad-plane')?.addEventListener('change', () => {
        dState.triadPlane = $('triad-plane').value || 'xy';
        if (dState.triadResult && dState.triadRenderMode === '2d') renderTriadTrajectory(dState.triadResult);
      });
      $('triad-pair-select')?.addEventListener('change', () => {
        dState.triadPairKey = $('triad-pair-select').value;
        if (dState.triadResult) renderTriadPairGeometry(dState.triadResult);
      });

      // 5. Superposition & Linear-Interference (#34)
      $('superpos-add-term')?.addEventListener('click', () => {
        const adapters = ctx.getState().adaptersState.adapters || [];
        if (!adapters.length || dState.superposTerms.length >= 8) return;
        const pick = adapters[dState.superposTerms.length % adapters.length];
        dState.superposTerms.push({ adapter_id: pick.adapter_id, scale: 1.0, rank_slice: '' });
        renderSuperposTerms();
        syncBusy();
      });
      $('superpos-run-btn')?.addEventListener('click', () => runSuperposition());
      $('superpos-export-btn')?.addEventListener('click', () => {
        if (dState.superposResult) downloadJson(dState.superposResult, `looking-glass-superposition-${Date.now()}.json`);
      });

      // 6. Multi-Prompt Batch Observatory (#41)
      $('batch-run-btn')?.addEventListener('click', () => runBatchObservatory());
      $('batch-export-json')?.addEventListener('click', () => {
        if (dState.batchResult) downloadJson(dState.batchResult, `looking-glass-batch-${Date.now()}.json`);
      });
      $('batch-export-csv')?.addEventListener('click', () => {
        if (!dState.batchResult?.csv) return;
        const blob = new Blob([dState.batchResult.csv], { type: 'text/csv;charset=utf-8' });
        const url = URL.createObjectURL(blob);
        const a = document.createElement('a');
        a.href = url;
        a.download = `looking-glass-batch-${Date.now()}.csv`;
        a.click();
        setTimeout(() => URL.revokeObjectURL(url), 1000);
      });
      $('batch-metric-select')?.addEventListener('change', () => {
        if (dState.batchResult) renderBatchObservatory(dState.batchResult);
      });

      renderPinnedChips();
      syncSpectralAdapterSelects();
      syncTriadAdapterOptions();
      syncSuperposAdapters();
      syncBusy();
    }

    /* ====================================================================
       6. MULTI-PROMPT BATCH OBSERVATORY (#41)
       ==================================================================== */

    function parseBatchPromptLines(text) {
      const lines = String(text || '').split(/\r?\n/).map((l) => l.trim()).filter(Boolean);
      return lines.map((line, idx) => {
        const sep = line.indexOf('|');
        if (sep > 0 && sep < 80) {
          const group = line.slice(0, sep).trim();
          const prompt = line.slice(sep + 1).trim();
          if (group && prompt) return { id: `p${idx}`, group_id: group, prompt };
        }
        return { id: `p${idx}`, group_id: `prompt-${idx}`, prompt: line };
      });
    }

    async function runBatchObservatory() {
      let body;
      try {
        const prompts = parseBatchPromptLines($('batch-prompts')?.value || '');
        if (!prompts.length) throw new Error('Enter at least 1 prompt (one per line) to run a batch.');
        const analyses = Array.from(document.querySelectorAll('#batch-analyses input:checked'), (n) => n.value);
        if (!analyses.length) throw new Error('Select at least one analysis (Diff Logit Lens, Triad, or Sweep).');
        const layers = parseLayersInput($('batch-layers')?.value || 'all');
        const max_prompts = Math.max(1, Math.min(64, Number($('batch-max-prompts')?.value || 16)));
        if (prompts.length > max_prompts) {
          throw new Error(`Entered ${prompts.length} prompts, exceeding the cap of ${max_prompts}. Raise the cap (up to 64) or remove prompts; no prompts were run.`);
        }
        const bootstrap_resamples = Math.max(0, Math.min(2000, Number($('batch-bootstrap')?.value || 200)));
        const condition_a = ctx.readCondition('a');
        const condition_b = ctx.readCondition('b');
        body = { prompts, analyses, layers, max_prompts, bootstrap_resamples };
        if (analyses.includes('diff_lens') || analyses.includes('sweep')) {
          body.condition_a = condition_a;
          body.condition_b = condition_b;
        }
        if (analyses.includes('triad')) {
          body.anchor = condition_a;
          body.conditions = dState.triadConditions.length >= 2
            ? dState.triadConditions.map((c) => c.kind === 'adapter'
              ? { kind: 'adapter', adapter_id: c.adapter_id, scale: Number(c.scale ?? 1) }
              : { kind: 'base' })
            : [condition_a, condition_b];
        }
      } catch (err) {
        setBanner('batch-status', err.message || String(err), true);
        return;
      }

      setBanner('batch-status', `Running bounded batch observatory across ${body.prompts.length} prompts…`);
      try {
        await ctx.runExclusive('Running multi-prompt batch observatory…', async () => {
          const res = await ctx.api('compare/batch', body);
          dState.batchResult = res;
          setBanner('batch-status', '');
          renderBatchObservatory(res);
          syncBusy();
        });
      } catch (err) {
        setBanner('batch-status', `Batch observatory failed: ${err.message || err}`, true);
      }
    }

    function renderBatchObservatory(res) {
      const box = $('batch-results');
      if (!box) return;
      box.hidden = false;

      const bar = $('batch-controls-bar');
      if (bar) {
        bar.replaceChildren();
        const ex = res.execution || {};
        bar.append(el('span', `mlg-pill ${ex.hooks_verified_zero ? 'ok' : 'err'}`,
          ex.hooks_verified_zero ? 'Hooks: 0 across all batch cycles' : 'HOOK LEAK DETECTED'));
        bar.append(el('span', 'mlg-pill', `Prompts: ${ex.completed_prompts}/${ex.requested_prompts}`));
        bar.append(el('span', 'mlg-pill', `Groups: ${ex.distinct_groups}`));
        bar.append(el('span', 'mlg-pill', `Bootstrap: ${ex.bootstrap_resamples}× group`));
        if (ex.stopped_early) bar.append(el('span', 'mlg-pill warn', `Stopped early: ${ex.stopped_early_reason}`));
      }
      const caveat = $('batch-caveat');
      if (caveat) caveat.textContent = res.note || '';

      const kpis = $('batch-kpis');
      if (kpis) {
        kpis.replaceChildren();
        const ex = res.execution || {};
        const addKpi = (label, val) => {
          const card = el('div', 'compare-stat-chip');
          card.append(el('span', 'stat-label', label), el('strong', 'stat-val', val));
          kpis.append(card);
        };
        addKpi('Completed', `${ex.completed_prompts ?? 0} / ${ex.requested_prompts ?? 0}`);
        addKpi('Groups', String(ex.distinct_groups ?? 0));
        addKpi('Elapsed', `${fmtNum(ex.elapsed_seconds, 2)}s`);
        addKpi('Analyses', (res.analyses || []).join(', '));
      }

      const [selAnalysis, selMetric] = String($('batch-metric-select')?.value || 'diff_lens:js_divergence').split(':');
      const rows = batchRows(res);

      const tbody = $('batch-table-tbody');
      if (tbody) {
        tbody.replaceChildren();
        for (const row of rows) {
          for (const [mName, s] of Object.entries(row.metrics || {})) {
            if (row.analysis === selAnalysis && mName !== selMetric && rows.length > 8) continue;
            const tr = document.createElement('tr');
            const iqrText = s.q25 == null || s.q75 == null ? '—' : `${fmtNum(s.iqr, 4)} (${fmtNum(s.q25, 3)}–${fmtNum(s.q75, 3)})`;
            const ciText = s.ci_low == null || s.ci_high == null ? '—' : `[${fmtNum(s.ci_low, 4)}, ${fmtNum(s.ci_high, 4)}]`;
            tr.append(
              el('td', '', row.analysis),
              el('td', '', `L${row.layer}`),
              el('td', '', row.tag),
              el('td', '', mName),
              el('td', '', `${s.valid_count} / ${s.null_count}`),
              el('td', '', s.median == null ? '—' : fmtNum(s.median, 4)),
              el('td', '', iqrText),
              el('td', '', ciText),
              el('td', '', s.mean == null ? '—' : fmtNum(s.mean, 4)),
            );
            tbody.append(tr);
          }
        }
      }

      const svgBox = $('batch-curve-svg');
      if (svgBox) {
        svgBox.replaceChildren();
        const series = batchSeries(rows, selAnalysis, selMetric);
        const pts = series.flatMap((s) => s.points);
        if (!pts.length) {
          svgBox.append(el('p', 'hint', `No non-null data points for ${selAnalysis} · ${selMetric}.`));
          return;
        }
        const W = 720, H = 200, pad = { t: 16, r: 20, b: 28, l: 56 };
        const pW = W - pad.l - pad.r, pH = H - pad.t - pad.b;
        const vals = [];
        for (const p of pts) {
          const s = p.metrics[selMetric];
          for (const v of [s.median, s.q25, s.q75, s.ci_low, s.ci_high]) {
            if (typeof v === 'number' && Number.isFinite(v)) vals.push(v);
          }
        }
        let minY = Math.min(...vals), maxY = Math.max(...vals);
        if (maxY - minY < 1e-9) { minY -= 0.5; maxY += 0.5; }
        const layers = [...new Set(pts.map(p=>p.layer))].sort((a,b)=>a-b);
        const xFor = (p) => (layers.length <= 1 ? pad.l + pW / 2 : pad.l + layers.indexOf(p.layer) / (layers.length - 1) * pW);
        const yFor = (v) => pad.t + pH - ((v - minY) / (maxY - minY)) * pH;
        const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': `Batch ${selAnalysis} ${selMetric} median and CI band` });
        for (const [seriesIndex, track] of series.entries()) {
        const pts = track.points;
        const color = PALETTE[seriesIndex % PALETTE.length];
        svgBox.append(el('span', 'mlg-pill', track.label));
        // Each pair/site has its own band and line.
        const ciPts = pts.filter((p) => p.metrics[selMetric].ci_low != null && p.metrics[selMetric].ci_high != null);
        if (ciPts.length >= 2) {
          const upper = ciPts.map((p) => `${xFor(p)},${yFor(p.metrics[selMetric].ci_high)}`).join(' ');
          const lower = [...ciPts].reverse().map((p) => `${xFor(p)},${yFor(p.metrics[selMetric].ci_low)}`).join(' ');
          svg.append(svgEl('polygon', { points: `${upper} ${lower}`, fill: color, 'fill-opacity': '0.16' }));
        }
        // IQR band
        if (pts.length >= 2) {
          const upper = pts.map((p) => `${xFor(p)},${yFor(p.metrics[selMetric].q75)}`).join(' ');
          const lower = [...pts].reverse().map((p) => `${xFor(p)},${yFor(p.metrics[selMetric].q25)}`).join(' ');
          svg.append(svgEl('polygon', { points: `${upper} ${lower}`, fill: color, 'fill-opacity': '0.28' }));
          const medLine = pts.map((p) => `${xFor(p)},${yFor(p.metrics[selMetric].median)}`).join(' ');
          svg.append(svgEl('polyline', { points: medLine, fill: 'none', stroke: color, 'stroke-width': '2.2' }));
        }
        pts.forEach((p, i) => {
          svg.append(svgEl('circle', { cx: xFor(p), cy: yFor(p.metrics[selMetric].median), r: 3.5, fill: color }));
          const lbl = svgEl('text', { x: xFor(p), y: H - 8, 'text-anchor': 'middle', 'font-size': '10', fill: '#555' });
          lbl.textContent = `L${p.layer}`;
          svg.append(lbl);
        });
        }
        svgBox.append(svg);
      }
    }

    bindEvents();

    return {
      setBusy(busy) {
        dState.busy = !!busy;
        syncBusy();
      },
      onAdaptersChanged() {
        syncSpectralAdapterSelects();
        syncTriadAdapterOptions();
        syncSuperposAdapters();
        syncBusy();
      },
      onCompareChanged() {
        syncLensPositionsFromCompare();
        dState.lensResult = null;
        if ($('dlens-results')) $('dlens-results').hidden = true;
        if (dState.sweepResult) renderPairedDiffHeatmap(dState.sweepResult);
        syncBusy();
      },
      onTabActivated(tab) {
        if (tab !== 'triad') disposeTriadThree();
        if (tab === 'lens') syncLensPositionsFromCompare();
        if (tab === 'spectral') syncSpectralAdapterSelects();
        if (tab === 'triad') {
          syncTriadAdapterOptions();
          if (dState.triadResult) renderTriadTrajectory(dState.triadResult);
        }
        if (tab === 'superposition') {
          syncSuperposAdapters();
        }
        syncBusy();
      },
      runDiffLens,
    };
  }

  global.MLGDistill = { create, batchRows, batchSeries };
})(typeof window !== 'undefined' ? window : globalThis);
