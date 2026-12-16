# Synthetic Ghost-Ratio oracle

`tests/ghost_ratio_oracles.py` is a dense CPU measurement reference for task #24.
Run `.\.venv\Scripts\python.exe tests/ghost_ratio_oracles.py` for finite JSON.
It uses column vectors and per-prompt operators `J[p, output, input]` in a
declared shared output basis. Prompt weights normalize to one; output rows
must already express the desired output metric.

The SVD of `F = stack(sqrt(w[p]) J[p])` defines the active input space.
Keep singular values strictly above `max(absolute_cutoff, relative_cutoff*smax)`.
Report active and complementary energy divided by `||dh||^2`, with undefined
fractions for a zero delta. The complement includes weak retained-spectrum
tails and exact kernel directions; its name is not a claim of semantic absence.
Cutoff curves retain every declared point, including failed rank thresholds.

Fixtures cover row space, kernel, near-null modes, rank deficiency, consistent
input/output basis rotations and weighted cross-prompt sign cancellation.
For `J1=diag(1,1,0)` and `J2=diag(1,-1,0)`, e2 is in `ker(E[J])`, but has
unit second-moment response energy. It is outside `ker(E[J.T J])`.
Independent eigendecomposition checks the energy projection. Tiny GPT-2/Llama
tests compare the reference with the shipped streamed second-moment estimator,
using independently differentiated uniform source injections.

A selected output kernel says nothing about omitted outputs. Even an exact
local kernel says nothing about finite edits: `f(x,y)=x+y^2` has zero derivative
along e2 at the origin but finite response `a^2` at any nonzero edit scale.
These are synthetic measurement tests; no trained checkpoint or semantic
transfer experiment is run, and no app UI or lens artifact format is changed.
