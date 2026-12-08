# Output files

New output folders are required. The workflow refuses to overwrite an existing
saved run. A failed run may contain only a subset of the files below.

| File | Contents |
|---|---|
| `manifest.json` | Version, configuration, input hashes, source hash, dependency versions, timing and provenance |
| `candidate_model.json` | Complete candidate pool before first-shell restriction, for calibration |
| `model.json` | Structural sites, selected candidate groups and FEFF references |
| `preprocessing.json`, `preprocessed.npz` | Input interpretation, selected preprocessing and arrays |
| `result.json` | Fit parameters, uncertainty diagnostics, path bindings, policy traces and quality state |
| `fit_report.csv`, `path_parameters.csv` | Tabular fit and path-level quantities |
| `feffit_report.txt` | Native Larch numerical report |
| `fit_curves.npz` | Saved curve arrays used for replotting |
| `report.html` | Per-sample report |
| `failure.json` | Failure information when caught by a CLI/batch wrapper |
| `first_shell_diagnostics.json` | Details of a failed first-shell isolation/mapping check when available |

Publication figures are exported as PNG, PDF and SVG by default. R-space plots
may show 0–6 Å; the shaded objective window indicates what was actually fitted.
A wider displayed curve is not a wider fitted window.

Two-step outputs add `calibration.json`, `batch_summary.json`,
`batch_summary.csv` and a cohort `index.html`. These retain each target's
link to the selected calibration. `rlef-validate` adds verification files.

Some run files deliberately record absolute input and FEFF-cache paths for
local reproducibility. When sharing results with another machine, preserve the
input/path provenance separately. Saved curves can be replotted without FEFF;
the original cache paths are still needed for a fresh fit from those paths.

RLEF saves quality categories and numerical evidence. It does not supply the
research project's external four-component Q score or runtime score M.
