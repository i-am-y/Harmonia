# Release validation: RLEF 1.0

Prepared on 2026-12-04. These checks establish packaging and selected numerical
contracts; they are not a new experimental benchmark or proof of structural accuracy.

| Check | Observed result |
|---|---|
| Source to wheel build | Passed; `rlef-1.0-py3-none-any.whl` |
| Wheel installation and version command | Passed; `RLEF 1.0` |
| Dependency imports / FEFF discovery / Arial | Passed on the local CPU environment |
| Portable regression tests | **43 passed, 0 failed, 0 skipped** |
| FEFF / torch / Larch forward spectrum agreement | 2 single-scattering paths × 3 parameter vectors × 301 k points; maximum absolute difference **3.764e-16** |
| Citation metadata | Passed the official CFF 1.2.0 JSON Schema |
| Example input generator and example argument interfaces | Executed successfully |

The regression tests cover complete split first shells, site weights and
degeneracies, FT isolation, shared-element ΔE₀, independent path parameters,
free-parameter counting, σ² shell bounds, missing-error handling, input reading,
the version entry point and portable configuration controls.

The forward check used an illustrative FCC copper cell and six theoretical
parameter vectors, with no fitting or policy training. Its agreement with
Larch is a consistency result, not an independent accuracy test.

## Environment and limits

Windows / Python 3.13.5 / CPU PyTorch. A dedicated virtual environment reused
the existing scientific dependencies via `--system-site-packages`; the built
wheel was then installed with `--no-deps`. This verifies import independence
from the original `ref` folder, but is not a fresh internet dependency solve.

CUDA, Linux/macOS and hosted GitHub Actions were not run during preparation.
The repository includes a CI matrix to perform platform checks after upload.
No full EXAFS benchmark or new scientific performance ranking was performed.
The host pyreadline3 dependency printed a console shutdown warning after the
successful test run; the test exit code was 0.

See [release-verification.json](release-verification.json) for exact dependency
versions and [source-provenance.json](source-provenance.json) for the original
source hashes. Four original tests requiring unpublished local benchmark CIFs
were not copied; the retained test suite has no skipped cases.
