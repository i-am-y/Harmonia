# RLEF

Physically constrained EXAFS fitting with local reinforcement learning.

**Version 1.0 · Longfei Hu · MIT license**

[中文说明](README.zh-CN.md) · [Installation](docs/installation.md) · [Usage](docs/usage.md) · [Method](docs/method.md) · [Output files](docs/outputs.md)

RLEF turns an absorption spectrum and structural input into an auditable fit:
preprocessed data, selected FEFF paths, fitted parameters, uncertainty diagnostics,
saved curves and publication figures. It combines numerical fitting with two
local PPO policies that search paths and refine parameter proposals.

![RLEF workflow](docs/assets/workflow.svg)

## What it does

- Reads energy–absorption tables and common transmission/fluorescence columns.
- Selects preprocessing and fitting windows using the existing numerical workflow.
- Builds FEFF path pools from a CIF, or from explicitly supplied local-path templates.
- Uses discrete PPO for path decisions and continuous PPO for parameter refinement.
- Retains variable projection, Adam screening and final constrained Larch fitting.
- Calibrates S₀² on the complete first shell of a structural standard, then fixes
  that value for a same-absorber, same-edge sample cohort.
- Saves parameter bindings, quality flags, input/source hashes and reusable curves.

Policies are trained afresh for each spectrum. RLEF does not ship a pretrained
cross-sample model. Calibration retains the complete structural first-shell
path set; its paths are not pruned by PPO.

## Install

Use Python 3.11–3.13 in a dedicated environment. From this repository's root:

```bash
python -m venv .venv
# Activate it: source .venv/bin/activate (Linux/macOS)
# Windows PowerShell: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install .
rlef --version
rlef --check-install
```

The command prints `RLEF 1.0`. `pip install .` installs this local repository;
it does not assume that the name `rlef` has been registered on PyPI.

Arial is the default figure font and is not bundled. If it is unavailable,
select a font explicitly with `--font-family "DejaVu Sans"` (also accepted by
`--check-install`). For GPU execution, install a suitable CUDA-enabled PyTorch
build first, then use `--device cuda`. See the [installation guide](docs/installation.md).

## First use

### Calibrate a standard

Supply your own measured spectrum and corresponding CIF:

```bash
rlef --xafs data/standard.csv --cif data/standard.cif --absorber Cu --calibrate-s02 --outdir outputs/standard
```

The first-shell path set preserves CIF coordination and site fractions. ΔE₀ is
shared only between paths with the same scattering element; ΔR and σ² remain
independent by path. The result is saved in `outputs/standard/result.json`.

### Run the two-step workflow

```text
data/cohort/
  standard/   spectrum.csv, structure.cif
  sample_a/   spectrum.csv, structure.cif
  sample_b/   spectrum.csv, structure.cif
```

```bash
rlef --batch data/cohort --two-step --reference data/cohort/standard --outdir outputs/cohort --workers 1
```

Each sample folder must contain exactly one `.csv`/`.txt` spectrum and one `.cif`.
Always identify the intended standard with `--reference`. The workflow transfers
its fitted S₀² only to matching absorber/edge samples. Inspect `index.html` and
`calibration.json` in the output directory before interpreting the targets.

### Python API

```python
from pathlib import Path
import rlef

cfg = rlef.Settings()
cfg.device = "cpu"                     # or "cuda"
standard = rlef.calibrate_s02(
    "data/standard.csv", "data/standard.cif",
    output_dir="outputs/standard_api", config=cfg,
    inputs=rlef.InputOptions(absorber="Cu"),
)
print(standard.status, standard.s02, standard.s02_stderr)
```

For dependent targets, prefer `rlef.fit_two_step()` so that calibration provenance
and same-edge checks are retained. It defaults to `in_place=True`; pass
`in_place=False, output_dir="outputs/cohort"` to keep output outside the input folders.
See [all public functions and examples](docs/usage.md).

## Reading a result

```python
import rlef
result = rlef.load_result("outputs/standard")
print(result.status, result.r_factor)
for path in result.parameters:
    print(path)
result.plot(output_dir="outputs/replotted_standard")
```

Quality states are `accepted`, `review`, `indeterminate` and `failed`.
A completed calculation or a small R-factor alone does not establish a reliable
structure. Report parameter errors, correlations, bounds and model assumptions
alongside the residual. The saved target errors are conditional on fixed S₀²;
the two-step workflow saves the calibration error separately and does not
automatically propagate it into every target parameter.

## Scientific scope

The default σ² interval is 0.003–0.020 Å². The same-site second-shell lower-bound
rule is an explicit research prior in this implementation, not a universal
Debye-model limit. The software provides fit and identifiability diagnostics,
not structural ground truth or a guarantee of a global optimum. The research
benchmark's Q/M scoring and full experimental datasets are outside this package.
See [method and limitations](docs/method.md).

## Development and citation

```bash
python -m pip install ".[test]"
python -m pytest -q
python -m build
```

The repository includes portable tests and a GitHub Actions workflow. Local
release checks are documented in [validation](docs/validation.md); a configured
CI workflow is not evidence of a completed cloud run.

Use the citation metadata in [CITATION.cff](CITATION.cff):

> Hu, Longfei. RLEF: Physically constrained EXAFS fitting with local reinforcement
> learning. Version 1.0 (2026).

No paper DOI or repository URL is invented. Add the actual archive DOI after
publication if one is assigned. Please also acknowledge the scientific tools
listed in [THIRD_PARTY.md](THIRD_PARTY.md).

Licensed under [MIT](LICENSE). Contributions: [CONTRIBUTING.md](CONTRIBUTING.md).
