# Geometry false-positive CPU fixtures (#20)

These deterministic synthetic regressions exercise future Bridge diagnostics
separately from the Phase 2 numeric oracles. They run no models and change no
production routes, artifacts, protocol fingerprints or decision thresholds.

From the repository root, reproduce the JSON diagnostic report and run the tests:

```powershell
.\.venv\Scripts\python.exe tests/geometry_false_positive_oracles.py
.\.venv\Scripts\python.exe -m pytest tests/test_geometry_false_positives.py -q
```

The seed is `20261215`; all calculations use CPU NumPy float64 and local random
generators. The shuffled baseline uses 64 deranged observation pairings, each
moving every row. Synthetic rows are individual observations, not multi-view
concept groups. This baseline describes geometry and is not a p-value, confidence
interval, or a substitute for #18's group-independent behavioral controls.

## Counterexamples

| Fixture | Geometry and support | Behavioral counterexample or limitation |
| --- | --- | --- |
| Identical 64 x 8 hidden states, opposite binary readouts | Biased and debiased CKA = 1; hidden cosine = 1; fixed external probe accuracy = 100% | Receiver predictions agree 0%; receiver accuracy = 0% |
| Independent 32 x 2048 normal features | Biased CKA about 0.98459; shuffled mean about 0.98462; debiased CKA about 0.00271 | High biased CKA is reproduced by unrelated row pairings |
| Two orthogonal 16D maps agreeing on eight fit basis anchors | Zero anchor discrepancy; numerical and participation anchor rank = 8; anchor supported energy = 1 | Cosine = -1 on unseen complement; supported energy = 0 there and 0.5 on equally weighted full basis |

The probe in the first fixture is a fixed coordinate classifier with analytically
known labels. Its perfect score measures information available to that external
classifier; the receiver has the opposite readout. No probe training or semantic
claim is involved. The complement fixture reports both
`fit_does_not_identify_unseen_complement` and, when appropriate,
`evaluation_contains_unsupported_directions`.

## Definitions and checks

Biased linear CKA is the normalized Frobenius inner product of centered linear
Gram matrices. The debiased variant uses zero-diagonal U-centered Grams, equivalent
to normalizing unbiased HSIC estimates. **The ratio itself is still generally
biased.** Negative values are retained. Constant features and numerically
degenerate denominators return JSON `null`; an identity/simplex Gram demonstrates
why debiased normalization can be undefined even when biased CKA is 1. The
degeneracy threshold is `1e-12` times the original Gram norm, applied separately
to both denominator factors. Definitions follow the
[original CKA reference notebook](https://colab.research.google.com/github/google-research/google-research/blob/master/representation_similarity/Demo.ipynb)
and [Kornblith et al. (2019)](https://proceedings.mlr.press/v97/kornblith19a.html).

Support is the **uncentered** anchor row span for a linear map without an
intercept. Singular values are retained strictly above
`max(absolute_cutoff, relative_cutoff * largest_singular_value)`. The report
records both declared cutoffs, their applied value, numerical rank and the full
singular spectrum. Participation rank is `(sum(s^2))^2 / sum(s^4)` over the full
spectrum, independently of the numerical cutoff; zero anchors give `null`.
Held-out supported energy is `sum(||x P||^2) / sum(||x||^2)` using the retained
anchor projector `P`. Zero held-out energy gives `null` and an explicit warning.
Any nonzero unsupported fraction above the numerical tolerance `1e-10` warns.

Tests compare CKA with an independent feature-space formula and a scalar-loop
off-diagonal HSIC U-statistic. Diagonal analytic examples check cutoffs, ranks
and support energy. Consistent orthogonal coordinate changes preserve CKA,
shuffled baselines, readout logits, support fractions and the complement
counterexample. Random generation and helpers leave inputs and global RNG alone.

Integration regressions call the existing `analyze_bridge` API: perfect saved-map
geometry, CKA and an external probe still produce `inconclusive` with
`missing_behavioral_evaluation`; exact fit on declared thin support does so as
well, including after a basis rotation. The synthetic report likewise carries
`behavioral_evidence: not_supplied` and `causal_transfer_status: inconclusive`.
Actual transfer decisions continue to require the disjoint groups, matched nulls,
intended gain, off-target budget and paired uncertainty in
[TRANSFER_PROTOCOL.md](TRANSFER_PROTOCOL.md) and
[TRANSFER_EVIDENCE.md](TRANSFER_EVIDENCE.md). The helpers here are test references,
not a production fitting, similarity, or transfer API.
