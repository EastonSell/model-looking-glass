# Cancellation-aware Jacobian sensitivity oracle (Task #10)

Run the deterministic CPU fixture from the repository root:

```powershell
.\.venv\Scripts\python.exe -m pytest tests/test_jacobian_cancellation.py -q
```

The independent dense NumPy reference lives in
`tests/jacobian_sensitivity_oracles.py`; regression checks include the existing
`LensFit` and `JacobianLens.transport`. This is separate from Phase 2 Task #8.
It needs no model download, API key, GPU or live experiment. No runtime routes
or fitted-lens artifact formats change.

For supplied operators `J[prompt, output, input]`, a fixed input perturbation
`dh`, and normalized nonnegative prompt weights `w`:

* Mean-lens response energy: `||sum_p w_p J_p dh||^2`.
* Mean squared local response: `sum_p w_p ||J_p dh||^2`.
* Second moment: `G = sum_p w_p J_p^T J_p`, so the second quantity is `dh^T G dh`.
* Their difference is `response_variance`. This can be positive for same-sign
  responses of different magnitudes and does not itself identify cancellation.
* With `r_p = J_p dh`, directional cancellation is the norm deficit
  `c = 1 - ||sum_p w_p r_p|| / sum_p w_p ||r_p||`, clipped to `[0,1]` for
  roundoff. Same-direction responses give zero; a zero mean of nonzero responses
  gives one. Noncollinear responses can give partial cancellation, too.

All energies use the squared Euclidean norm of the declared output coordinates,
without dividing by output width. Operators must share that basis across
prompts. Defaults are equal prompt weights, regardless of valid token counts.
Reports expose normalized weights, sample count, output basis/count and two
dimensionless tolerances. `atol` (default `1e-12`, retained as the argument name)
scales the energy reference `trace(G) * ||dh||^2`. Mean squared response at or
below that threshold is classified as locally inactive for the declared sample
at this resolution. There is no fixed absolute energy floor: rescaling `dh`
or all operators preserves labels within finite float64 arithmetic. A zero
perturbation has its own label; an all-zero operator is locally inactive.

For active directions, `c > rtol` (default `1e-10`) flags cancellation. It is
full averaging cancellation when `||sum_p w_p r_p|| <= rtol * sum_p w_p ||r_p||`,
and partial otherwise. `cancellation_fraction` is undefined (`None`) for zero
or locally inactive responses. Reports expose the norm terms, energy reference
and inactivity threshold. No field calls response variance cancellation energy.

| Fixture | Weights | `dh` | Mean-lens energy | Mean squared response / `dh^T G dh` |
|---|---|---|---:|---:|
| `J1=diag(1,1)`, `J2=diag(1,-1)` | `1/2, 1/2` | `e2` | 0 | 1 |
| Same operators | `3/4, 1/4` | `e2` | 1/4 | 1 |
| Same operators | `1, 0` | `e2` | 1 | 1 |
| Add a zero third input/output dimension to both | `1/2, 1/2` | `e3` | 0 | 0 |

The first row has opposite per-prompt responses `(0,1)` and `(0,-1)` in the
shared synthetic final-residual basis `(y1,y2)`. Its zero mean is explicitly
classified as averaging cancellation. The third-dimensional fixture is locally
inactive for both supplied operators. Thus the kernel of the mean Jacobian
can include directions absent from the kernel of the second moment.

The equal-weight pair has cancellation fraction `1`; the `3:1` pair has
fraction `1/2` and response variance `3/4`. Scalar operators `J1=[1]`, `J2=[3]`
with `dh=1` have mean energy `4`, mean squared response `5` and variance `1`,
but cancellation fraction `0`: their responses point the same way. Regression
checks preserve active, cancelling and inactive labels at perturbation scales
`1`, `1e-6`, `1e-9`, and under sign reversal.

These are synthetic operators, not logits or semantic scores. If operators
cover selected outputs, conclusions cover only those outputs. For the existing
J-lens, each per-prompt matrix already includes its own position reduction;
forming a second moment of those matrices cannot recover sensitivity cancelled
inside that earlier reduction. Task #11 owns any production estimator and its
prompt/output weighting contract.

Neither cancellation nor local inactivity proves semantic transfer, causal
silence, or absence of a finite nonlinear behavioral effect. This fixture
establishes a measurement counterexample only.
