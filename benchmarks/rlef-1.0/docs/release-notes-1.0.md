# RLEF 1.0

Initial packaged release by Longfei Hu, distributed under the MIT license.

RLEF combines automatic spectrum preprocessing and FEFF path construction with
local discrete/continuous PPO decisions, numerical candidate screening, and
final constrained Larch fitting. It includes complete-first-shell S₀²
calibration, dependent cohort fitting, saved result diagnostics and replotting.

This release provides the `rlef` Python package, `rlef`, `rlef-doctor` and
`rlef-validate` commands, English/Chinese documentation, examples, citation
metadata and portable regression tests. It uses version **1.0** throughout.

The CLI σ² default now agrees with the configuration's 0.003 Å² floor.
New font/device installation checks and explicit cache/FEFF overrides support
portable use. Core PPO/search and numerical fitting algorithms are retained
from the supplied `ref` source snapshot.

Known scope: target errors remain conditional on fixed S₀²; the current σ²
shell rule is a research prior; the release does not include experimental
benchmark datasets or claim universal framework superiority. See the validation
document for what was actually tested before packaging.
