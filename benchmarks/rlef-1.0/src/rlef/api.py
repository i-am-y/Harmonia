"""Public Python workflow API. No parsing of command-line arguments."""

from copy import deepcopy
from dataclasses import asdict
from datetime import datetime
from pathlib import Path

from .config import Settings
from .options import InputOptions, PlotOptions, RunOptions, default_cache_dir
from .results import load_result, FitResult, BatchResult


def _configure(config, inputs, plots, cache_dir):
    config = deepcopy(config) if config is not None else Settings()
    inputs = deepcopy(inputs) if inputs is not None else InputOptions()
    plots = plots or PlotOptions()
    inputs.validate()
    plots.validate()
    if inputs.rmax is not None:
        config.rmax_cap = inputs.rmax
    config.validate()
    if config.physics.diagnostic:
        raise ValueError(
            "The reduced diagnostic template is internal to preprocessing."
        )
    options = RunOptions(
        **asdict(inputs),
        plots=plots,
        cache_dir=(
            Path(cache_dir).expanduser().resolve() if cache_dir else default_cache_dir()
        )
    )
    return config, options


def fit(
    spectrum, cif, *, output_dir, config=None, inputs=None, plots=None, cache_dir=None
) -> FitResult:
    """Fit a spectrum/CIF pair with independent path ΔE0 and σ².

    S02 is fixed to config.physics.s02. Use calibrate_s02 first to determine it
    from a structural standard, or fit_two_step for a calibrated cohort.
    A new output directory is required; existing runs are never overwritten.
    """
    cfg, options = _configure(config, inputs, plots, cache_dir)
    if cfg.physics.calibrate_s02:
        raise ValueError("Use rlef.calibrate_s02() to calibrate a structural reference.")
    from .workflow import run_sample

    out = Path(output_dir).expanduser().resolve()
    run_sample(Path(spectrum).resolve(), Path(cif).resolve(), options, cfg, out)
    return load_result(out)


def calibrate_s02(
    spectrum,
    cif,
    *,
    output_dir,
    config=None,
    inputs=None,
    plots=None,
    cache_dir=None,
    rmax=None
) -> FitResult:
    """First-shell S02 calibration with complete CIF coordination fixed.

    All split SS contributions from every absorber site are retained with their
    original degeneracies and fractions. The uncorrected FT window is derived
    from unfitted FEFF peaks. An explicit rmax must isolate the full first shell.
    DeltaE0 is shared by scattering chemical element across absorber sites;
    deltaR and sigma2 remain independent for every path.
    """
    inputs = deepcopy(inputs) if inputs is not None else InputOptions()
    if rmax is not None:
        inputs.rmax = rmax
    cfg, options = _configure(config, inputs, plots, cache_dir)
    cfg.physics.calibrate_s02 = True
    cfg.physics.s02_source = "First-shell structural standard; CIF coordination fixed"
    from .workflow import run_sample

    out = Path(output_dir).expanduser().resolve()
    run_sample(Path(spectrum).resolve(), Path(cif).resolve(), options, cfg, out)
    return load_result(out)


def fit_templates(
    spectrum,
    templates,
    *,
    output_dir,
    config=None,
    inputs=None,
    plots=None,
    cache_dir=None,
    template_rmax=None
) -> FitResult:
    """Fit one spectrum with element-selected SS paths from several CIFs.

    Example templates: {"N": "FeN.cif", "Ga": "FeGa3.cif"}. Explicitly specify
    the absorbing element in InputOptions. These are local-path templates, not
    a crystallographic phase mixture. S02 stays fixed. template_rmax optionally
    restricts prototype Reff before path selection (independent of the FT window).
    """
    import math

    cfg, options = _configure(config, inputs, plots, cache_dir)
    if cfg.physics.calibrate_s02 or options.site is not None:
        raise ValueError("Template mode uses fixed S02 and a single local absorber.")
    if not isinstance(templates, dict) or not templates or not options.absorber:
        raise ValueError("Provide a scatterer-to-CIF dict and explicit absorber.")
    if template_rmax is not None and (
        not math.isfinite(template_rmax) or template_rmax <= 0
    ):
        raise ValueError("template_rmax must be finite and positive.")
    source = {k: Path(v).expanduser().resolve() for k, v in templates.items()}
    from .workflow import run_sample

    out = Path(output_dir).expanduser().resolve()
    run_sample(
        Path(spectrum).resolve(),
        None,
        options,
        cfg,
        out,
        templates=source,
        template_rmax=template_rmax,
    )
    return load_result(out)


def fit_two_step(
    data_dir,
    *,
    reference=None,
    output_dir=None,
    run_name=None,
    in_place=True,
    workers=1,
    config=None,
    inputs=None,
    plots=None,
    cache_dir=None,
    calibration_rmax=None
) -> BatchResult:
    """Calibrate a standard's complete first shell, then fit its same-edge cohort.

    Each sample directory must contain one CSV/TXT spectrum and one CIF. With
    in_place=True results go to SAMPLE/fit_results/RUN. The overview goes to
    DATA/fit_runs/RUN unless output_dir is supplied. For workers > 1, call this
    from a script protected by ``if __name__ == '__main__':``.
    """
    cfg, options = _configure(config, inputs, plots, cache_dir)
    if (
        isinstance(workers, bool)
        or not isinstance(workers, int)
        or not 1 <= workers <= 4
    ):
        raise ValueError("workers must be an integer from 1 to 4.")
    if calibration_rmax is not None and not cfg.rmin < calibration_rmax <= 6:
        raise ValueError("Require rmin < calibration_rmax <= 6 Angstrom.")
    options.batch = Path(data_dir).expanduser().resolve()
    options.reference = Path(reference).expanduser().resolve() if reference else None
    options.outdir = Path(output_dir).expanduser().resolve() if output_dir else None
    options.run_name = run_name or datetime.now().strftime("rlef_%Y%m%d_%H%M%S_%f")
    options.in_place, options.workers = in_place, workers
    options.calibration_rmax = calibration_rmax
    from .two_step import run_two_step

    return run_two_step(options, cfg)
