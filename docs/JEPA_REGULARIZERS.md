# Controlled JEPA Regularizer Ablation (#27)

## Methods Compared at Matched Compute

`looking_glass/jepa_regularizers.py` compares four learning objectives on
identical verified semantic views (`#26`), identical low-rank projector
architecture, identical AdamW step budget, and identical seeds:

1. **`plain`**: MSE alignment only.
2. **`whitening`**: MSE alignment + `||Cov(z) - I||_F^2 / d`.
3. **`sigreg`**: MSE alignment + Sketched Isotropic Gaussian Regularization
   (1D Epps-Pulley characteristic-function test on random unit slices against
   `N(0, 1)`).
4. **`polarreg`**: MSE alignment + radial norm concentration around `sqrt(d)`
   and hyperspherical angular uniformity (`log E[exp(-2 ||u_i - u_j||^2)]`).

## Theory Assumptions vs. Experimental Mismatch

These are predictor-only, frozen-target MSE experiments with no learned encoder.
The primary methods were rechecked against [LeJEPA, section 4.2.3](https://arxiv.org/html/2511.08544v3#S4.SS2.SSS3)
and [PolarReg, sections 2.2 and 2.4](https://arxiv.org/html/2611.31216v1#S2.SS4).
The implementation is a bounded diagnostic ablation, not a reproduction of the
papers' encoder training or their reported accuracy:

- `sigreg` uses a normalized discrete Gaussian-weighted characteristic-function
  discrepancy (16 slices, 9 knots on [-3,3]). The paper uses a sample-count-scaled
  trapezoidal Epps-Pulley integral (example: 17 knots on [-5,5]); loss scales and
  regularization weights are not directly comparable.
- `polarreg` is a radial/angular surrogate: squared deviation from sqrt(d) plus
  log-mean-exp pairwise repulsion. The paper matches radial and inner-product
  distributions by quantiles, then constructs detached target embeddings with
  normalized angular steps and radial rescaling. This surrogate omits those
  operations and must not be presented as the paper's PolarReg implementation.

- **Whitening**: assumes full-rank well-conditioned batch covariances; fails
  when batch size `<= d` or target activations are legitimately low-rank.
  A rank-r linear predictor also has covariance rank at most r regardless of
  sample size. Consequently `||Cov(z)-I||_F^2/d >= (d-r)/d`; rank 4 in dimension
  8 has a floor of 0.5 even with unlimited data. Finite fit samples tighten this
  to rank at most min(r, d_in, d_out, N_fit-1). Reports expose this cap and floor.
  SIGReg operates on the same restricted support and cannot create missing
  predictor directions; a small sliced discrepancy does not prove full rank.
- **SIGReg**: Cramér-Wold isotropic Gaussianity assumes continuous i.i.d.
  samples targeting an isotropic Gaussian; frozen transformer residual clouds
  are discrete and anisotropic, so forcing isotropy can distort task axes.
- **PolarReg**: angular uniformity assumes concept states should spread
  uniformly across the hypersphere, whereas semantic concept families cluster.
- **Separation from Procrustes**: this learning-objective experiment is kept
  strictly separate from post-hoc subspace-whitened Procrustes. **No method is
  an automatic upgrade.**

## Tuning, Diagnostics & Failed Runs

- Hyperparameter tuning (`reg_weight_grid`) uses **calibration groups only**;
  held-out `test` groups are scored once per selected configuration.
- Reports radial/angular diagnostics, participation/effective/numerical rank,
  collapse checks, held-out causal response and off-target damage with
  Bonferroni-adjusted paired group Hoeffding intervals, and retains all failed
  or nonfinite runs explicitly in `failed_runs`.
- `declare_regularizer_protocol` freezes dataset/configuration before training;
  passing it to the runner validates the full declaration. For compatibility,
  omitted declarations are constructed from the request before training. Input
  representation fingerprints accompany the report.
- Both scorers are finite [0,1] contracts. Invalid calibration/test scores retain
  the seed as `failed_scoring`, with no partial seed entering an aggregate.
- Each regularizer has paired gain and damage differences against `plain`,
  matched by seed and concept group. Four gain/damage pairs and three direct
  gain/damage pairs give 14 intervals, each at `familywise_alpha / 14`. Seeds
  are averaged within concepts, never counted as independent concept groups.
  Missing seeds produce explicit partial/incomplete states; failed runs remain
  visible and incomplete paired comparisons cannot establish superiority.
