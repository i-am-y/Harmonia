# Installation

## Python and dependencies

Use a dedicated Python 3.11–3.13 environment. The package depends on NumPy,
SciPy, PyTorch, xraylarch, xraydb, pymatgen, lmfit and Matplotlib. The release
pins xraylarch to 2025.3.0 because the differentiable engine follows that
version's path/interpolation conventions. Updating Larch requires numerical
agreement checks, not merely a successful import.

```bash
python -m venv .venv
# Linux/macOS:
source .venv/bin/activate
# Windows PowerShell uses: .\.venv\Scripts\Activate.ps1
python -m pip install --upgrade pip
python -m pip install .
```

Use `python -m pip install -e ".[test]"` for source development. To install a
release wheel, run `python -m pip install /path/to/rlef-1.0-py3-none-any.whl`.
Dependencies still need to be installed; the wheel is not a standalone executable.

## GPU

Install the CUDA-enabled PyTorch build appropriate for your driver and platform
using the [official PyTorch selector](https://pytorch.org/get-started/locally/)
before installing RLEF. Then check the requested device:

```bash
rlef --check-install --device cuda
```

Use `--device cuda` in CLI runs, or `cfg.device = "cuda"` in Python. The PPO
networks and differentiable screening use PyTorch on that device. FEFF generation,
preprocessing components and final Larch optimization still perform CPU work.
GPU utilization is therefore not an end-to-end progress indicator. RLEF 1.0
has no multi-GPU job scheduler; `--workers` starts 1–4 target processes on the
selected device and may multiply its memory use.

## FEFF

RLEF uses `feff6l`; no FEFF binary is redistributed in this repository.
Discovery order is `RLEF_FEFF6L`, the package engine directory, Larch's
platform-specific bundled binary, then `PATH`. A manually supplied executable
must match your operating system and CPU architecture.

```powershell
$env:RLEF_FEFF6L = "C:/tools/feff6l.exe"
```

```bash
export RLEF_FEFF6L=/path/to/feff6l
```

See [Larch installation](https://xraypy.github.io/xraylarch/installation.html)
for its own environment and executable distribution. `--check-install` checks
discovery; it does not run a FEFF calculation.

## Fonts and cache

Arial is requested explicitly. It is not silently substituted. Where Arial
is unavailable, select another installed font:

```bash
rlef --check-install --font-family "DejaVu Sans"
rlef --xafs sample.csv --cif sample.cif --outdir outputs/sample --font-family "DejaVu Sans"
```

The Python equivalent is `rlef.PlotOptions(font_family="DejaVu Sans")`.
Default raster output is 600 dpi; PDF and SVG are also exported.

FEFF cache files live under `%LOCALAPPDATA%/rlef/cache/feff` on Windows and
`~/.cache/rlef/cache/feff` otherwise. `RLEF_CACHE_DIR` or `--cache-dir` overrides
the complete cache location. Run-specific files go to the chosen output folder,
not into the installed Python package.

## Installation checks

```bash
rlef --version
rlef --check-install
python -m rlef.doctor --font-family "DejaVu Sans"
```

The local preparation used Windows / Python 3.13 with CPU PyTorch. Other
platforms are covered by the configured CI matrix but must pass their actual
CI/device checks before being described as validated. See [validation](validation.md).
