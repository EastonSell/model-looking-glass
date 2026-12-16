# Directional gain and finite patch response

`looking_glass.patch_response.analyze_patch_response` analyzes supplied CPU
tensors without running a model. Declare a fixed baseline output, `dh`, the
local directional derivative `J_h dh`, and finite outputs at every predeclared
signed scale. Use one consistent site, token, readout and output metric. Inputs
are detached/copied; at most 32 distinct scales, 65,536 coordinates per vector
and 2,097,152 total elements are allowed. Failed/nonfinite arithmetic rejects.

The report contains `||J_h dh||/||dh||`, finite gain, actual/predicted response
norms, and `||actual-a J_h dh||` normalized separately by actual and predicted
response. Exact zero denominators yield `None`; small nonzero responses remain
visible. Optional target outputs provide signed projected progress and
`1-||patched-target||/||baseline-target||` (Euclidean restoration, not JS/TV).
Negative restoration, negative progress and progress above one are retained.
Norms alone do not establish an intended task improvement or transfer pass.

This is an explicit Python analysis API. The Phase 2 sweep request/response
contract is unchanged. Integration tests collect actual forwards from that
existing controlled HTTP sweep on tiny GPT-2/Qwen3 models at signed scales,
compare to an independent final-readout JVP, and verify null/restoration
controls, base/adapter tensors, active selection and hook cleanup.

The nilpotent CPU fixture `N=[[0,10],[0,0]]` has eigenvalues zero and gain 10
along e2. A nonlinear fixture retains scale-dependent error and overshoot.
A fixed local operator differs from a composition of different layer
Jacobians. No Crouzeix theorem is used to claim a transformer bound, and these
tests require no training, model download or GPU execution.
