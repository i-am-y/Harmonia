# Usage

## Input contract

Provide a text table with energy and μ(E), preferably with a header such as
`energy_eV,mu`. Delimiters may be commas, semicolons or whitespace. Recognized
intensity headers include `I0,I1`/`I0,It` for transmission and `I0,If` for
fluorescence. Explicit `--energy-col` and `--signal-col` accept header names or
zero-based column indices. Use `--energy-unit eV` or `--energy-unit keV` when
units are ambiguous. Input is μ(E), not an already Fourier-transformed spectrum.

Energy values are sorted and duplicate observations are averaged. Ambiguous
columns, flat/insufficient signals and excessive invalid rows are rejected
with an explanation. The corresponding CIF defines the structural model or
path template; a good residual does not independently validate that choice.

## Single fit with fixed S₀²

```bash
rlef --xafs data/sample.csv --cif data/sample.cif --absorber Cu --edge K --s02 0.85 --s02-source "Independent calibration" --outdir outputs/sample
```

Replace 0.85 with your own calibration. Without an explicit calibration,
0.85 is an assumption and is recorded as such. For full linked provenance,
use the two-step workflow instead of manually copying one number.

Common controls:

| Option | Meaning |
|---|---|
| `--kmin`, `--kmax`, `--rmax` | Explicit fit/preprocessing window controls |
| `--seed` | Per-spectrum random seed; default 0 |
| `--quick` | Smaller search/training budget, not a guarantee of equal quality |
| `--device cpu/cuda` | Device for PyTorch computations |
| `--no-ms` | Exclude multiple-scattering candidates |
| `--cache-dir` | Reusable FEFF cache directory |
| `--font-family`, `--plot-dpi` | Explicit figure font and raster resolution |
| `--preprocess-only` | Stop after preprocessing outputs; this still constructs FEFF paths and performs numerical background selection |

Run `rlef --help` for all options. Bounds are described in [method](method.md).

## Calibration and two-step fitting

```bash
rlef --xafs standard.csv --cif standard.cif --calibrate-s02 --absorber Fe --outdir outputs/standard
rlef --batch data/cohort --two-step --reference data/cohort/standard --outdir outputs/two_step --workers 1
```

The calibration window is derived from the complete first shell and theoretical
FT peak isolation. `--calibration-rmax` can set a justified upper limit; it
must contain the complete first shell while excluding unresolved higher-shell
contributions. Infeasible or ambiguous calibration is reported, not repaired
by dropping required structural paths.

The standard and targets must share absorber and edge. Each sample directory
must contain one `.csv`/`.txt` and one `.cif`. Explicitly select `--reference`;
the legacy discovery fallback recognizes a folder named `Cu`, which should
not be relied on for general datasets.

The CLI writes under `--outdir` unless `--in-place` is selected. The Python API
has a different inherited default: `in_place=True`. Use the following pattern
to keep inputs and results separate and to support Windows multiprocessing:

```python
import rlef

def main():
    config = rlef.Settings()
    config.device = "cpu"
    batch = rlef.fit_two_step(
        "data/cohort", reference="data/cohort/standard",
        output_dir="outputs/two_step_api", in_place=False,
        workers=1, config=config,
    )
    print(batch.s02, batch.exit_code, batch.index)

if __name__ == "__main__":
    main()
```

## Public API

| Function / class | Purpose |
|---|---|
| `fit(spectrum, cif, *, output_dir, ...)` | Fixed-S₀² sample fit |
| `calibrate_s02(spectrum, cif, *, output_dir, ...)` | Complete-first-shell standard fit |
| `fit_two_step(data_dir, *, reference, ...)` | Linked standard and cohort |
| `fit_templates(spectrum, templates, *, output_dir, ...)` | Explicit element-selected single-scattering templates |
| `load_result(path)` | Read `result.json` without fitting |
| `plot_result(result, *, output_dir, options)` | Replot saved curves |
| `Settings`, `PhysicsConfig`, `RLConfig` | Numerical/physical/search configuration |
| `InputOptions`, `PlotOptions` | Input interpretation and figure controls |
| `FitResult`, `BatchResult` | Saved result and cohort accessors |

## Explicit local-path templates

```python
import rlef

cfg = rlef.Settings()
cfg.physics.s02 = 0.85  # replace with your justified calibration
result = rlef.fit_templates(
    "data/catalyst.csv", {"N": "data/FeN.cif", "S": "data/FeS.cif"},
    output_dir="outputs/catalyst", config=cfg,
    inputs=rlef.InputOptions(absorber="Fe", edge="K"),
    template_rmax=3.0,
)
```

These files are supplied by the user and are not bundled. Templates define
allowed local scatterers, not proven crystalline phases or a phase-mixture
fraction. This mode fixes S₀² and uses a single local absorber; it cannot be
used for bulk standard calibration.

## Saved reports

```bash
rlef-validate outputs/sample
```

Validation writes a numerical-consistency summary in the specified output
directory. It is an explicit write operation, not a structural truth check.
To replot without fitting, use `rlef.load_result(...).plot(output_dir=...)`.
