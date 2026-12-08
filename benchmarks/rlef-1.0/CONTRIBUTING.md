# Contributing

Install with `python -m pip install -e ".[test]"`, then run `python -m pytest -q`.
Keep changes to numerical contracts explicit: units, degeneracy/site weights,
parameter sharing, independent-information counts, objective windows and
uncertainty handling must agree across screening, policy evaluation and Larch.

A fitting-method change should include a focused test or numerical comparison.
Do not replace missing uncertainties with zero or silently discard failed runs.
Keep examples independent of private datasets. Describe the tested platform and
dependency versions rather than claiming untested cross-platform/GPU validation.

For a bug report, include a minimal shareable input, the command/configuration,
the RLEF version and relevant error/diagnostic output. Remove private paths and
credentials from shared logs. Contributions are distributed under this project's MIT license.
