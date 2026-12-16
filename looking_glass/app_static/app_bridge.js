/* Cross-Model Bridge Workspace UI (#31).
 *
 * Four always-visible scorecards consuming versioned saved reports (#28/#29/#30/#25):
 *   1. Held-out Geometry, Rank & Support
 *   2. Held-out Causal Gain vs. Shuffled & Random Null Bands (paired Hoeffding intervals)
 *   3. Off-Target Damage vs. Declared Budget
 *   4. Active / Low-Sensitivity Energy with base_fixed / adapted Lens Badges
 *
 * Design invariants:
 *   - Read-only over saved reports (or POST /api/bridge/analyze); never launches
 *     live GPU injections or training.
 *   - Geometry alone (cosine, CKA, relative squared error, visual similarity)
 *     NEVER promotes the evidence gate to "pass".
 *   - Negative causal gains and damage breaches are preserved without clipping.
 *   - Undefined / null ratios render as "—", never coerced to 0.
 *   - Every visual chart includes an accessible table alternative.
 */
(function (global) {
  'use strict';

  const SVG_NS = 'http://www.w3.org/2000/svg';
  const BRIDGE_REPORT_FORMAT = 'model-looking-glass-bridge-analysis-v1';
  const EVIDENCE_DECISION_FORMAT = 'model-looking-glass-transfer-decision-v1';
  const GEOMETRY_NON_TRANSFER_NOTE =
    'Geometry (cosine, CKA, relative squared error, or visual similarity) does NOT establish causal transfer. ' +
    'Only the held-out behavioral evidence gate against paired shuffled-anchor and random-subspace controls can pass.';

  function fmt(v, digits = 4) {
    if (typeof v !== 'number' || !Number.isFinite(v)) return '—';
    return v.toFixed(digits);
  }

  function fmtPct(v, digits = 1) {
    if (typeof v !== 'number' || !Number.isFinite(v)) return '—';
    return `${(v * 100).toFixed(digits)}%`;
  }

  function svgEl(tag, attrs) {
    const n = document.createElementNS(SVG_NS, tag);
    if (attrs) {
      for (const [k, v] of Object.entries(attrs)) n.setAttribute(k, String(v));
    }
    return n;
  }

  /**
   * Pure deterministic view-model builder for the 4 always-visible scorecards.
   * Exported on MLGBridge so Node/Python rendering fixtures can test pass,
   * failed/negative-outcome, rank-deficient, and incomplete/missing states directly.
   */
  function buildBridgeViewModel(report, sensitivityInput) {
    const hasReport = report && typeof report === 'object';
    const format = hasReport ? (report.format || null) : null;
    const validFormat = !hasReport || format === BRIDGE_REPORT_FORMAT || format === EVIDENCE_DECISION_FORMAT;

    // Normalize behavior / evidence gate payload from either #29 analysis report or standalone #30 decision.
    let gate = null;
    let evidenceState = 'missing';
    let issues = [];
    let protocolScope = null;
    if (hasReport && format === EVIDENCE_DECISION_FORMAT) {
      gate = report;
      evidenceState = report.evidence_state || 'missing';
      issues = Array.isArray(report.issues) ? [...report.issues] : [];
      protocolScope = report.scope || null;
    } else if (hasReport && validFormat && report.behavior && typeof report.behavior === 'object') {
      evidenceState = report.behavior.evidence_state || 'missing';
      issues = Array.isArray(report.behavior.issues) ? [...report.behavior.issues] : [];
      const dec = report.behavior.decision;
      if (dec && typeof dec === 'object') {
        gate = dec.gate && typeof dec.gate === 'object' ? dec.gate : dec;
        protocolScope = (gate && gate.scope) || dec.scope || null;
      }
    }

    // Evidence gate status: geometry alone can NEVER yield 'pass'.
    let gateStatus = 'inconclusive';
    if (!hasReport) {
      gateStatus = 'missing';
      issues = ['no_saved_report_loaded'];
    } else if (!validFormat) {
      gateStatus = 'inconclusive';
      issues = [`unsupported_report_format:${String(format)}`];
    } else if (gate && (gate.status === 'pass' || gate.status === 'fail' || gate.status === 'inconclusive')) {
      gateStatus = gate.status;
      if (Array.isArray(gate.issues)) {
        issues = Array.from(new Set([...issues, ...gate.issues]));
      }
    } else if (hasReport && report.behavior && report.behavior.status === 'fail') {
      gateStatus = 'fail';
    } else {
      gateStatus = 'inconclusive';
      if (!issues.length) issues = ['missing_behavioral_evaluation'];
    }

    // 1. Scorecard: Held-out Geometry, Rank & Support
    const rawGeom = hasReport && report.geometry && typeof report.geometry === 'object' ? report.geometry : null;
    let geometryCard;
    if (!rawGeom) {
      geometryCard = {
        state: 'missing',
        rankDeficient: false,
        zeroTargetEnergy: false,
        fitRank: null,
        numericalRank: null,
        rankRtol: null,
        weightedSquaredError: null,
        relativeSquaredError: null,
        sourceSupportedEnergyFraction: null,
        targetSupportedEnergyFraction: null,
        conditionNumber: null,
        singularValues: [],
        warnings: ['No saved geometry report loaded.'],
      };
    } else {
      const fitRank = typeof rawGeom.fit_rank === 'number' ? rawGeom.fit_rank : null;
      const numRank = typeof rawGeom.numerical_rank === 'number' ? rawGeom.numerical_rank : null;
      const rankDeficient = (numRank !== null && numRank === 0) || (fitRank !== null && numRank !== null && numRank < fitRank);
      const zeroTargetEnergy = rawGeom.relative_squared_error === null || rawGeom.target_energy === 0;
      const warnings = [];
      if (numRank === 0) warnings.push('Rank-zero map (numerical_rank = 0): bridge carries no supported directions.');
      else if (rankDeficient) warnings.push(`Rank-deficient map (numerical_rank ${numRank} < fit_rank ${fitRank}).`);
      if (zeroTargetEnergy) warnings.push('Zero target energy: relative squared error is undefined (null).');
      if (typeof rawGeom.source_supported_energy_fraction === 'number' && rawGeom.source_supported_energy_fraction < 0.5) {
        warnings.push(`Low source supported energy (${fmtPct(rawGeom.source_supported_energy_fraction)}).`);
      }
      if (typeof rawGeom.target_supported_energy_fraction === 'number' && rawGeom.target_supported_energy_fraction < 0.5) {
        warnings.push(`Low target supported energy (${fmtPct(rawGeom.target_supported_energy_fraction)}).`);
      }
      geometryCard = {
        state: rankDeficient ? 'rank_deficient' : 'present',
        rankDeficient,
        zeroTargetEnergy,
        fitRank,
        numericalRank: numRank,
        rankRtol: rawGeom.rank_rtol ?? null,
        weightedSquaredError: rawGeom.weighted_squared_error ?? null,
        relativeSquaredError: rawGeom.relative_squared_error ?? null,
        sourceSupportedEnergyFraction: rawGeom.source_supported_energy_fraction ?? null,
        targetSupportedEnergyFraction: rawGeom.target_supported_energy_fraction ?? null,
        conditionNumber: rawGeom.condition_number ?? null,
        singularValues: Array.isArray(rawGeom.singular_values) ? rawGeom.singular_values : [],
        warnings,
      };
    }

    // 2. Scorecard: Held-out Causal Gain vs Shuffled & Random Null Bands
    const intended = gate && gate.intended && typeof gate.intended === 'object' ? gate.intended : null;
    const minImprovement = gate && gate.thresholds && typeof gate.thresholds.min_improvement === 'number'
      ? gate.thresholds.min_improvement : null;
    const uncertainty = gate && gate.uncertainty && typeof gate.uncertainty === 'object' ? gate.uncertainty : null;
    const contrastKeys = [
      ['effect_minus_baseline', 'Effect − Baseline'],
      ['effect_minus_shuffled_anchor', 'Effect − Shuffled Anchor Null'],
      ['effect_minus_random_subspace', 'Effect − Random Subspace Null'],
    ];
    let transferCard;
    if (!intended) {
      transferCard = {
        state: 'missing',
        evidenceState,
        minImprovement,
        uncertainty,
        contrasts: contrastKeys.map(([key, label]) => ({
          key, label, mean: null, ciLow: null, ciHigh: null, clearsThreshold: null, negative: false,
        })),
        hasNegativeOutcome: false,
        allClear: false,
        warnings: ['Behavioral transfer contrasts are missing or incomplete; cannot establish transfer.'],
      };
    } else {
      const contrasts = contrastKeys.map(([key, label]) => {
        const entry = intended[key];
        if (!entry || typeof entry !== 'object') {
          return { key, label, mean: null, ciLow: null, ciHigh: null, clearsThreshold: false, negative: false };
        }
        const iv = Array.isArray(entry.interval) && entry.interval.length === 2 ? entry.interval : [null, null];
        const mean = typeof entry.mean === 'number' && Number.isFinite(entry.mean) ? entry.mean : null;
        return {
          key,
          label,
          mean,
          ciLow: typeof iv[0] === 'number' && Number.isFinite(iv[0]) ? iv[0] : null,
          ciHigh: typeof iv[1] === 'number' && Number.isFinite(iv[1]) ? iv[1] : null,
          clearsThreshold: entry.clears_threshold === true && mean !== null &&
            Number.isFinite(iv[0]) && Number.isFinite(iv[1]) && iv[0] <= mean && mean <= iv[1] &&
            minImprovement !== null && iv[0] > minImprovement,
          negative: mean !== null && mean < 0,
        };
      });
      const hasNegativeOutcome = contrasts.some((c) => c.negative);
      const allClear = contrasts.every((c) => c.clearsThreshold === true);
      const warnings = [];
      if (hasNegativeOutcome) warnings.push('Negative causal gain observed on one or more contrasts (preserved unclipped).');
      if (!allClear) warnings.push('One or more paired lower bounds fail to clear the predeclared minimum improvement.');
      transferCard = {
        state: allClear ? 'pass' : (gateStatus === 'fail' ? 'fail' : 'inconclusive'),
        evidenceState,
        minImprovement,
        uncertainty,
        contrasts,
        hasNegativeOutcome,
        allClear,
        warnings,
      };
    }

    // 3. Scorecard: Off-Target Damage vs Declared Budget
    const rawDamage = gate && gate.damage && typeof gate.damage === 'object' ? gate.damage : null;
    let damageCard;
    if (!rawDamage) {
      damageCard = {
        state: 'missing',
        mean: null,
        ciLow: null,
        ciHigh: null,
        budget: gate?.thresholds?.max_damage ?? null,
        observedBreach: null,
        upperBoundWithinBudget: null,
        warnings: ['Off-target damage evaluation is missing; safety budget is unverified.'],
      };
    } else {
      const iv = Array.isArray(rawDamage.interval) && rawDamage.interval.length === 2 ? rawDamage.interval : [null, null];
      const finite = (x) => typeof x === 'number' && Number.isFinite(x);
      const budget = gate?.thresholds?.max_damage;
      const measured = finite(rawDamage.mean) && finite(budget) && rawDamage.budget === budget;
      const observedBreach = rawDamage.observed_breach === true || (measured && rawDamage.mean > budget);
      const withinBudget = measured && !observedBreach && rawDamage.upper_bound_within_budget === true &&
        finite(iv[0]) && finite(iv[1]) && iv[0] <= rawDamage.mean && rawDamage.mean <= iv[1] && iv[1] <= budget;
      const warnings = [];
      if (observedBreach) warnings.push('FAIL: Observed off-target damage exceeds the declared damage budget.');
      else if (!withinBudget) warnings.push('Inconclusive: Upper confidence bound of off-target damage exceeds budget.');
      damageCard = {
        state: observedBreach ? 'fail' : (withinBudget ? 'pass' : 'inconclusive'),
        mean: typeof rawDamage.mean === 'number' && Number.isFinite(rawDamage.mean) ? rawDamage.mean : null,
        ciLow: typeof iv[0] === 'number' && Number.isFinite(iv[0]) ? iv[0] : null,
        ciHigh: typeof iv[1] === 'number' && Number.isFinite(iv[1]) ? iv[1] : null,
        budget: typeof rawDamage.budget === 'number' && Number.isFinite(rawDamage.budget) ? rawDamage.budget : null,
        observedBreach,
        upperBoundWithinBudget: withinBudget,
        warnings,
      };
    }

    // 4. Scorecard: Active / Low-Sensitivity Energy & Lens Basis Badges
    const sens = sensitivityInput || (hasReport && report.sensitivity) || null;
    let sensitivityCard;
    if (!sens || typeof sens !== 'object') {
      sensitivityCard = {
        state: 'missing',
        lensBasis: null,
        crossBasis: false,
        cutoff: null,
        rows: [],
        warnings: ['Sensitivity / Ghost-Ratio producer is not implemented yet (task #25 is open). Attached fields are externally supplied.'],
      };
    } else {
      const lensBasis = sens.lens_basis || sens.basis || 'unknown';
      const crossBasis = Boolean(sens.cross_basis);
      const cutoff = sens.cutoff ?? sens.rank_rtol ?? sens.threshold ?? null;
      const rawRows = Array.isArray(sens.layers) ? sens.layers : (Array.isArray(sens.curves) ? sens.curves : []);
      const rows = rawRows.map((r, idx) => {
        const active = typeof r.active_energy_fraction === 'number' ? r.active_energy_fraction
          : (typeof r.low_sensitivity_energy_fraction === 'number' ? 1 - r.low_sensitivity_energy_fraction : null);
        const low = typeof r.low_sensitivity_energy_fraction === 'number' ? r.low_sensitivity_energy_fraction
          : (typeof r.ghost_ratio === 'number' ? r.ghost_ratio
            : (active !== null ? 1 - active : null));
        return {
          label: r.label || (r.layer !== undefined ? `L${r.layer}` : `Row ${idx}`),
          site: r.site || 'block',
          supportedRank: r.supported_rank ?? null,
          activeEnergyFraction: active,
          lowSensitivityEnergyFraction: low,
          lensBasis: r.lens_basis || lensBasis,
        };
      });
      const warnings = ['Externally supplied sensitivity fields; task #25 producer is not implemented yet.'];
      if (crossBasis) warnings.push('Cross-basis projection: lens basis differs from target adapter basis.');
      if (lensBasis === 'external_hooks_unverified' || lensBasis === 'unknown') {
        warnings.push('Unverified lens basis: confirm base_fixed vs adapted provenance.');
      }
      sensitivityCard = {
        state: 'present',
        lensBasis,
        crossBasis,
        cutoff,
        rows,
        warnings,
      };
    }

    // A saved status alone cannot establish a pass. Require agreement and complete numeric bounds.
    const behaviorAgrees = format === EVIDENCE_DECISION_FORMAT ||
      (report?.behavior?.status === 'pass' && report?.behavior?.evidence_state === 'present');
    const passSupported = validFormat && gate?.format === EVIDENCE_DECISION_FORMAT &&
      evidenceState === 'present' && gate?.evidence_state === 'present' && behaviorAgrees &&
      issues.length === 0 && transferCard.allClear && damageCard.state === 'pass';
    if (gateStatus === 'pass' && !passSupported) {
      gateStatus = damageCard.observedBreach ? 'fail' : 'inconclusive';
      issues.push('passing_status_without_consistent_complete_evidence');
    }
    if (!validFormat || (gateStatus !== 'pass' && !passSupported)) {
      if (transferCard.state === 'pass') transferCard.state = 'inconclusive';
      if (damageCard.state === 'pass') damageCard.state = 'inconclusive';
    }

    return {
      format,
      syntheticFixture: report?.synthetic_fixture === true,
      validFormat,
      gateStatus,
      evidenceState,
      issues,
      displayText: (gate && gate.display_text) || (hasReport && report.scope) || 'No saved Cross-Model Bridge report loaded.',
      antiOverclaimNote: GEOMETRY_NON_TRANSFER_NOTE,
      sampleSize: (gate && gate.sample_size) || (hasReport && report.sample_size) || null,
      protocolScope,
      fingerprints: {
        report: hasReport ? (report.fingerprint || null) : null,
        artifact: hasReport ? (report.artifact_fingerprint || null) : null,
        sourceCapture: hasReport ? (report.source_capture_fingerprint || null) : null,
        targetCapture: hasReport ? (report.target_capture_fingerprint || null) : null,
        protocol: (hasReport && report.behavior && report.behavior.protocol_fingerprint) || (gate && gate.protocol_fingerprint) || null,
        evidence: (hasReport && report.behavior && report.behavior.evidence_fingerprint) || (gate && gate.evidence_fingerprint) || null,
      },
      cards: {
        geometry: geometryCard,
        transfer: transferCard,
        damage: damageCard,
        sensitivity: sensitivityCard,
      },
    };
  }

  /**
   * Built-in deterministic rendering fixtures covering:
   *  - pass
   *  - failed (negative causal gain + observed damage budget breach)
   *  - rank_deficient (numerical_rank = 0 / < fit_rank)
   *  - incomplete (geometry present, missing behavioral evaluation -> inconclusive)
   */
  const FIXTURES = {
    pass: {
      synthetic_fixture: true,
      format: BRIDGE_REPORT_FORMAT,
      fingerprint: 'a'.repeat(64),
      artifact_fingerprint: 'b'.repeat(64),
      source_capture_fingerprint: 'c'.repeat(64),
      target_capture_fingerprint: 'd'.repeat(64),
      sample_size: { rows: 1024, groups: 512 },
      geometry: {
        weighted_squared_error: 0.142,
        target_energy: 1.85,
        relative_squared_error: 0.0768,
        source_supported_energy_fraction: 0.89,
        target_supported_energy_fraction: 0.91,
        fit_rank: 4,
        numerical_rank: 4,
        rank_rtol: 1e-6,
        condition_number: 2.34,
        singular_values: [1.41, 1.12, 0.88, 0.60],
      },
      behavior: {
        status: 'pass',
        evidence_state: 'present',
        issues: [],
        protocol_fingerprint: 'e'.repeat(64),
        evidence_fingerprint: 'f'.repeat(64),
        decision: {
          gate: {
  "format": "model-looking-glass-transfer-decision-v1",
  "status": "pass",
  "evidence_state": "present",
  "issues": [],
  "protocol_fingerprint": "cc284ad8b05f41c19d39d848f7a093b17ef4de8dee9f4212d8d2b380d898da80",
  "evidence_fingerprint": "1405aadec1b2bf9c742a11bce277895bdefd7034d46ac518609832263faea0ed",
  "scope": {
    "source_model_fingerprint": "41cf6794ba4200b839c53531555f0f3998df4cbb01a4d5cb0b94e3ca5e23947d",
    "target_model_fingerprint": "34a04005bcaf206eec990bd9637d9fdb6725e0a0c0d4aebf003f17f4c956eb5c",
    "task": "held-out country capitals",
    "endpoint": "receiver exact-answer success in [0,1]",
    "intervention": "layer 0 block at declared last subject token; strength 1"
  },
  "sample_size": {
    "groups": 512,
    "cases": 1024
  },
  "observed_cases": 1024,
  "candidate_id": "candidate-0",
  "intended": {
    "effect_minus_baseline": {
      "mean": 0.8,
      "interval": [
        0.6591990848191777,
        0.9408009151808224
      ],
      "group_count": 512,
      "radius": 0.14080091518082236,
      "clears_threshold": true
    },
    "effect_minus_shuffled_anchor": {
      "mean": 0.8,
      "interval": [
        0.6591990848191777,
        0.9408009151808224
      ],
      "group_count": 512,
      "radius": 0.14080091518082236,
      "clears_threshold": true
    },
    "effect_minus_random_subspace": {
      "mean": 0.8,
      "interval": [
        0.6591990848191777,
        0.9408009151808224
      ],
      "group_count": 512,
      "radius": 0.14080091518082236,
      "clears_threshold": true
    }
  },
  "damage": {
    "mean": 0.0,
    "interval": [
      -0.14080091518082236,
      0.14080091518082236
    ],
    "group_count": 512,
    "radius": 0.14080091518082236,
    "budget": 0.2,
    "observed_breach": false,
    "upper_bound_within_budget": true
  },
  "thresholds": {
    "min_improvement": 0.05,
    "max_damage": 0.2
  },
  "provenance": "caller_supplied_consistency_checked; registration timing and execution not independently attested",
  "uncertainty": {
    "method": "bonferroni_group_hoeffding",
    "familywise_alpha": 0.05,
    "candidate_count": 1,
    "simultaneous_bounds": 4,
    "per_bound_alpha": 0.0125
  },
  "display_text": "Pass: held-out country capitals / receiver exact-answer success in [0,1]; models 41cf6794ba42 -> 34a04005bcaf; intervention: layer 0 block at declared last subject token; strength 1; 1024/1024 cases, 512 declared held-out concept families. Applies only to this model pair, intervention, endpoint and registered candidate family.",
  "fingerprint": "6269311f9ab89f8a066ec21459cce04fa577a55895d70e4fe08cc590c0709ff3"
},
        },
      },
      sensitivity: {
        lens_basis: 'base_fixed',
        cross_basis: false,
        cutoff: 1e-3,
        layers: [
          { layer: 0, site: 'block', supported_rank: 8, active_energy_fraction: 0.72, low_sensitivity_energy_fraction: 0.28 },
          { layer: 1, site: 'block', supported_rank: 6, active_energy_fraction: 0.61, low_sensitivity_energy_fraction: 0.39 },
        ],
      },
    },
    failed: {
      format: BRIDGE_REPORT_FORMAT,
      fingerprint: '1'.repeat(64),
      artifact_fingerprint: '2'.repeat(64),
      source_capture_fingerprint: '3'.repeat(64),
      target_capture_fingerprint: '4'.repeat(64),
      sample_size: { rows: 32, groups: 8 },
      geometry: {
        weighted_squared_error: 0.09,
        target_energy: 2.0,
        relative_squared_error: 0.045,
        source_supported_energy_fraction: 0.94,
        target_supported_energy_fraction: 0.93,
        fit_rank: 4,
        numerical_rank: 4,
        rank_rtol: 1e-6,
        condition_number: 1.5,
        singular_values: [1.2, 1.0, 0.9, 0.8],
      },
      behavior: {
        status: 'fail',
        evidence_state: 'complete',
        issues: ['observed_damage_budget_breach', 'effect_minus_shuffled_anchor_not_established'],
        decision: {
          gate: {
            format: EVIDENCE_DECISION_FORMAT,
            status: 'fail',
            evidence_state: 'complete',
            issues: ['observed_damage_budget_breach', 'effect_minus_shuffled_anchor_not_established'],
            sample_size: { cases: 32, groups: 8 },
            thresholds: { min_improvement: 0.05, max_damage: 0.05 },
            uncertainty: { method: 'bonferroni_group_hoeffding', familywise_alpha: 0.05, per_bound_alpha: 0.00625, candidate_count: 2 },
            intended: {
              effect_minus_baseline: { mean: -0.14, interval: [-0.36, 0.08], clears_threshold: false },
              effect_minus_shuffled_anchor: { mean: -0.22, interval: [-0.44, 0.00], clears_threshold: false },
              effect_minus_random_subspace: { mean: -0.09, interval: [-0.31, 0.13], clears_threshold: false },
            },
            damage: { mean: 0.18, interval: [0.06, 0.30], budget: 0.05, observed_breach: true, upper_bound_within_budget: false },
            display_text: 'Fail: strong geometry fit did NOT transfer; negative gain and observed off-target damage breach.',
          },
        },
      },
      sensitivity: {
        lens_basis: 'adapted',
        cross_basis: true,
        cutoff: 1e-3,
        layers: [
          { layer: 0, site: 'block', supported_rank: 4, active_energy_fraction: 0.15, low_sensitivity_energy_fraction: 0.85 },
        ],
      },
    },
    rank_deficient: {
      format: BRIDGE_REPORT_FORMAT,
      fingerprint: '5'.repeat(64),
      artifact_fingerprint: '6'.repeat(64),
      source_capture_fingerprint: '7'.repeat(64),
      target_capture_fingerprint: '8'.repeat(64),
      sample_size: { rows: 16, groups: 4 },
      geometry: {
        weighted_squared_error: 1.4,
        target_energy: 1.4,
        relative_squared_error: 1.0,
        source_supported_energy_fraction: 0.12,
        target_supported_energy_fraction: 0.0,
        fit_rank: 4,
        numerical_rank: 0,
        rank_rtol: 1e-6,
        condition_number: null,
        singular_values: [],
      },
      behavior: {
        status: 'inconclusive',
        evidence_state: 'missing',
        issues: ['missing_behavioral_evaluation'],
        decision: null,
      },
      sensitivity: {
        lens_basis: 'base_fixed',
        cross_basis: false,
        cutoff: 1e-3,
        layers: [
          { layer: 0, site: 'block', supported_rank: 0, active_energy_fraction: 0.0, low_sensitivity_energy_fraction: 1.0 },
        ],
      },
    },
    incomplete: {
      format: BRIDGE_REPORT_FORMAT,
      fingerprint: '9'.repeat(64),
      artifact_fingerprint: '0'.repeat(64),
      source_capture_fingerprint: 'a'.repeat(64),
      target_capture_fingerprint: 'b'.repeat(64),
      sample_size: { rows: 20, groups: 5 },
      geometry: {
        weighted_squared_error: 0.25,
        target_energy: 1.0,
        relative_squared_error: 0.25,
        source_supported_energy_fraction: 0.80,
        target_supported_energy_fraction: 0.78,
        fit_rank: 3,
        numerical_rank: 2,
        rank_rtol: 1e-6,
        condition_number: 4.2,
        singular_values: [1.0, 0.238],
      },
      behavior: {
        status: 'inconclusive',
        evidence_state: 'missing',
        issues: ['missing_behavioral_evaluation'],
        decision: null,
      },
    },
  };

  function create(root, deps) {
    const $ = (id) => document.getElementById(id);
    const api = deps.api;
    let currentReport = null;
    let currentSensitivity = null;

    function el(tag, cls, text) {
      const node = document.createElement(tag);
      if (cls) node.className = cls;
      if (text !== undefined) node.textContent = text;
      return node;
    }

    function render(report, sensitivity) {
      currentReport = report || null;
      currentSensitivity = sensitivity || null;
      const vm = buildBridgeViewModel(currentReport, currentSensitivity);

      const banner = $('bridge-gate-banner');
      if (banner) {
        banner.replaceChildren();
        const badgeCls = vm.gateStatus === 'pass' ? 'ok' : (vm.gateStatus === 'fail' ? 'err' : 'warn');
        banner.append(
          el('span', `mlg-pill ${badgeCls}`, `Evidence Gate: ${vm.gateStatus.toUpperCase()}`),
          el('span', 'mlg-pill', `Evidence: ${vm.evidenceState}`),
        );
        if (vm.syntheticFixture) banner.append(el('span', 'mlg-pill warn', 'Synthetic fixture'));
        if (vm.sampleSize) {
          banner.append(el('span', 'mlg-pill', `Cases: ${vm.sampleSize.cases ?? vm.sampleSize.rows ?? '—'} · Groups: ${vm.sampleSize.groups ?? '—'}`));
        }
        if (vm.issues.length) {
          banner.append(el('span', 'mlg-pill warn', `Issues: ${vm.issues.join(', ')}`));
        }
      }
      if ($('bridge-scope-text')) $('bridge-scope-text').textContent = vm.displayText;
      if ($('bridge-caveat-note')) $('bridge-caveat-note').textContent = vm.antiOverclaimNote;

      // Scorecard 1: Geometry, Rank & Support
      const g = vm.cards.geometry;
      const gBox = $('bridge-card-geometry-body');
      if (gBox) {
        gBox.replaceChildren();
        const gStatus = g.state === 'missing' ? 'warn' : (g.rankDeficient ? 'warn' : 'ok');
        gBox.append(el('p', `mlg-pill ${gStatus}`, g.state === 'missing' ? 'Missing' : (g.rankDeficient ? 'Rank-Deficient' : 'Full Supported Rank')));
        for (const w of g.warnings) gBox.append(el('p', 'hint', w));
        const tbl = document.createElement('table');
        tbl.innerHTML = '<thead><tr><th>Metric</th><th>Value</th></tr></thead>';
        const tb = document.createElement('tbody');
        const rows = [
          ['Relative squared error', fmt(g.relativeSquaredError, 4)],
          ['Weighted squared error', fmt(g.weightedSquaredError, 4)],
          ['Source supported energy', fmtPct(g.sourceSupportedEnergyFraction)],
          ['Target supported energy', fmtPct(g.targetSupportedEnergyFraction)],
          ['Fit / Numerical rank', `${g.fitRank ?? '—'} / ${g.numericalRank ?? '—'}`],
          ['Rank tolerance (rtol)', g.rankRtol == null ? '—' : String(g.rankRtol)],
          ['Supported condition #', fmt(g.conditionNumber, 3)],
          ['Singular spectrum', g.singularValues.length ? g.singularValues.map((x) => fmt(x, 3)).join(', ') : '—'],
        ];
        for (const [k, v] of rows) {
          const tr = document.createElement('tr');
          tr.append(el('td', '', k), el('td', '', v));
          tb.append(tr);
        }
        tbl.append(tb);
        gBox.append(tbl);
      }

      // Scorecard 2: Held-out Causal Gain vs Null Bands
      const t = vm.cards.transfer;
      const tBox = $('bridge-card-transfer-body');
      if (tBox) {
        tBox.replaceChildren();
        const tStatus = t.state === 'pass' ? 'ok' : (t.state === 'fail' ? 'err' : 'warn');
        tBox.append(el('span', `mlg-pill ${tStatus}`, `Causal Transfer: ${t.state.toUpperCase()}`));
        if (t.uncertainty) {
          tBox.append(el('span', 'mlg-pill', `Bonferroni α/(4K): ${fmt(t.uncertainty.per_bound_alpha, 5)} (K=${t.uncertainty.candidate_count ?? '—'})`));
        }
        for (const w of t.warnings) tBox.append(el('p', 'hint', w));
        // Interval SVG
        const W = 420, H = 96, padL = 135, padR = 20;
        const svg = svgEl('svg', { viewBox: `0 0 ${W} ${H}`, role: 'img', 'aria-label': 'Held-out causal gain paired intervals vs threshold' });
        const xMap = (v) => padL + ((Math.max(-1, Math.min(1, v)) + 1) / 2) * (W - padL - padR);
        svg.append(svgEl('line', { x1: xMap(0), y1: 8, x2: xMap(0), y2: H - 10, stroke: '#999', 'stroke-dasharray': '2,2' }));
        if (t.minImprovement !== null) {
          svg.append(svgEl('line', { x1: xMap(t.minImprovement), y1: 8, x2: xMap(t.minImprovement), y2: H - 10, stroke: '#1c5cab', 'stroke-width': '1.5' }));
        }
        t.contrasts.forEach((c, i) => {
          const y = 24 + i * 24;
          const lbl = svgEl('text', { x: 4, y: y + 4, 'font-size': '10', fill: '#333' });
          lbl.textContent = c.label;
          svg.append(lbl);
          if (c.ciLow !== null && c.ciHigh !== null) {
            const color = c.negative ? '#c93b3b' : (c.clearsThreshold ? '#1baf7a' : '#d48d00');
            svg.append(svgEl('line', { x1: xMap(c.ciLow), y1: y, x2: xMap(c.ciHigh), y2: y, stroke: color, 'stroke-width': '3' }));
            if (c.mean !== null) svg.append(svgEl('circle', { cx: xMap(c.mean), cy: y, r: 4, fill: color }));
          }
        });
        tBox.append(svg);

        const tbl = document.createElement('table');
        tbl.innerHTML = '<thead><tr><th>Contrast</th><th>Mean</th><th>Paired CI</th><th>Clears Min</th></tr></thead>';
        const tb = document.createElement('tbody');
        for (const c of t.contrasts) {
          const tr = document.createElement('tr');
          tr.append(
            el('td', '', c.label),
            el('td', '', fmt(c.mean, 4)),
            el('td', '', c.ciLow == null || c.ciHigh == null ? '—' : `[${fmt(c.ciLow, 4)}, ${fmt(c.ciHigh, 4)}]`),
            el('td', '', c.clearsThreshold == null ? '—' : (c.clearsThreshold ? 'Yes' : 'No')),
          );
          tb.append(tr);
        }
        tbl.append(tb);
        tBox.append(tbl);
      }

      // Scorecard 3: Off-Target Damage vs Declared Budget
      const d = vm.cards.damage;
      const dBox = $('bridge-card-damage-body');
      if (dBox) {
        dBox.replaceChildren();
        const dStatus = d.state === 'pass' ? 'ok' : (d.state === 'fail' ? 'err' : 'warn');
        dBox.append(el('span', `mlg-pill ${dStatus}`, `Off-Target Damage: ${d.state.toUpperCase()}`));
        for (const w of d.warnings) dBox.append(el('p', 'hint', w));
        const tbl = document.createElement('table');
        tbl.innerHTML = '<thead><tr><th>Metric</th><th>Value</th></tr></thead>';
        const tb = document.createElement('tbody');
        for (const [k, v] of [
          ['Observed damage mean', fmt(d.mean, 4)],
          ['Paired damage CI', d.ciLow == null || d.ciHigh == null ? '—' : `[${fmt(d.ciLow, 4)}, ${fmt(d.ciHigh, 4)}]`],
          ['Declared budget (max_damage)', fmt(d.budget, 4)],
          ['Observed breach', d.observedBreach == null ? '—' : (d.observedBreach ? 'YES (FAIL)' : 'No')],
          ['Upper bound within budget', d.upperBoundWithinBudget == null ? '—' : (d.upperBoundWithinBudget ? 'Yes' : 'No')],
        ]) {
          const tr = document.createElement('tr');
          tr.append(el('td', '', k), el('td', '', v));
          tb.append(tr);
        }
        tbl.append(tb);
        dBox.append(tbl);
      }

      // Scorecard 4: Active / Low-Sensitivity Energy & Lens Basis Badges
      const s = vm.cards.sensitivity;
      const sBox = $('bridge-card-sensitivity-body');
      if (sBox) {
        sBox.replaceChildren();
        const basisLabel = s.lensBasis ? `Lens Basis: ${s.lensBasis}` : 'Lens Basis: Missing';
        const basisCls = s.lensBasis === 'base_fixed' ? 'ok' : (s.lensBasis === 'adapted' ? 'warn' : 'warn');
        sBox.append(el('span', `mlg-pill ${basisCls}`, basisLabel));
        if (s.crossBasis) sBox.append(el('span', 'mlg-pill err', 'CROSS-BASIS'));
        if (s.cutoff != null) sBox.append(el('span', 'mlg-pill', `Cutoff: ${s.cutoff}`));
        for (const w of s.warnings) sBox.append(el('p', 'hint', w));
        const tbl = document.createElement('table');
        tbl.innerHTML = '<thead><tr><th>Layer</th><th>Site</th><th>Supported Rank</th><th>Active Energy</th><th>Low-Sens (Ghost)</th><th>Basis</th></tr></thead>';
        const tb = document.createElement('tbody');
        if (!s.rows.length) {
          const tr = document.createElement('tr');
          const td = el('td', 'hint', 'No sensitivity rows loaded.');
          td.colSpan = 6;
          tr.append(td);
          tb.append(tr);
        } else {
          for (const r of s.rows) {
            const tr = document.createElement('tr');
            tr.append(
              el('td', '', r.label),
              el('td', '', r.site),
              el('td', '', r.supportedRank == null ? '—' : String(r.supportedRank)),
              el('td', '', fmtPct(r.activeEnergyFraction)),
              el('td', '', fmtPct(r.lowSensitivityEnergyFraction)),
              el('td', '', r.lensBasis),
            );
            tb.append(tr);
          }
        }
        tbl.append(tb);
        sBox.append(tbl);
      }

      return vm;
    }

    $('bridge-fixture-select')?.addEventListener('change', (ev) => {
      const key = ev.target.value;
      if (!key) return;
      const fx = FIXTURES[key];
      if (fx) {
        if ($('bridge-json-input')) $('bridge-json-input').value = JSON.stringify(fx, null, 2);
        render(fx, fx.sensitivity || null);
      }
    });

    $('bridge-load-json-btn')?.addEventListener('click', () => {
      const status = $('bridge-status');
      try {
        const raw = ($('bridge-json-input')?.value || '').trim();
        if (!raw) throw new Error('Paste a saved bridge analysis JSON report or pick a fixture.');
        const parsed = JSON.parse(raw);
        let sens = parsed.sensitivity || null;
        const sensRaw = ($('bridge-sens-input')?.value || '').trim();
        if (sensRaw) sens = JSON.parse(sensRaw);
        render(parsed, sens);
        if (status) { status.hidden = true; status.textContent = ''; }
      } catch (err) {
        if (status) { status.hidden = false; status.textContent = `Invalid JSON report: ${err.message || err}`; }
      }
    });

    $('bridge-analyze-api-btn')?.addEventListener('click', async () => {
      const status = $('bridge-status');
      try {
        const raw = ($('bridge-json-input')?.value || '').trim();
        if (!raw) throw new Error('Paste a POST /api/bridge/analyze request JSON (artifact_path, captures, descriptors).');
        const req = JSON.parse(raw);
        if (status) { status.hidden = false; status.textContent = 'Running read-only saved bridge analysis…'; }
        const res = await api('bridge/analyze', req);
        let sens = null;
        const sensRaw = ($('bridge-sens-input')?.value || '').trim();
        if (sensRaw) sens = JSON.parse(sensRaw);
        render(res, sens);
        if (status) { status.hidden = true; status.textContent = ''; }
      } catch (err) {
        if (status) { status.hidden = false; status.textContent = `Bridge analysis failed: ${err.message || err}`; }
      }
    });

    // Always render initial 4 scorecards in explicit missing-data state.
    render(null, null);

    return {
      render,
      setActive() {},
    };
  }

  const exported = {
    create,
    buildBridgeViewModel,
    FIXTURES,
    BRIDGE_REPORT_FORMAT,
    EVIDENCE_DECISION_FORMAT,
    GEOMETRY_NON_TRANSFER_NOTE,
  };
  global.MLGBridge = exported;
  if (typeof module !== 'undefined' && module.exports) {
    module.exports = exported;
  }
})(typeof window !== 'undefined' ? window : globalThis);
