"""Orchestrate one sample independently of command-line parsing."""

from pathlib import Path
import sys


def run_sample(
    xafs, cif, args, settings, outdir, *, templates=None, template_rmax=None
):
    from rlef.runtime import initialize

    initialize()
    import time, hashlib, importlib.metadata
    from rlef import __version__
    from rlef.preprocess.reader import read_xafs
    from rlef.preprocess.pipeline import prepare_raw, run_preprocess
    from rlef.fitting.model import build_model, build_template_model
    from rlef.fitting.calibration import restrict_first_shell, FirstShellCalibrationError
    from dataclasses import replace
    from rlef.fitting.physics import FitProblem
    from rlef.fitting.fitter import run_fit_workflow
    from rlef.fitting.report import write_json, save_report, save_preprocess
    from rlef.fitting.parameterization import (
        CALIBRATION_PARAMETERIZATION, calibration_parameterization_sha256,
        validate_calibration_parameterization,
    )

    outdir.mkdir(parents=True, exist_ok=True)
    if (outdir / "result.json").exists() or (outdir / "manifest.json").exists():
        raise ValueError(
            f"Output already contains a run: {outdir}. Choose a new --outdir."
        )
    started = time.perf_counter()
    manifest = dict(
        sample=Path(xafs).stem,
        version=__version__,
        settings=settings.as_dict(),
        input_files={
            str(Path(p).resolve()): hashlib.sha256(Path(p).read_bytes()).hexdigest()
            for p in ([xafs, *templates.values()] if templates else (xafs, cif))
        },
        python=sys.version,
        dependencies={
            name: importlib.metadata.version(name)
            for name in ("numpy", "scipy", "torch", "xraylarch", "pymatgen")
        },
    )
    manifest["input_options"] = dict(
        allow_short_preedge=getattr(args, "allow_short_preedge", False),
        energy_col=args.energy_col,
        signal_col=args.signal_col,
        energy_unit=args.energy_unit,
        e0=args.e0,
    )
    if settings.physics.calibrate_s02:
        manifest.update(
            calibration_parameterization=CALIBRATION_PARAMETERIZATION,
            calibration_parameterization_sha256=calibration_parameterization_sha256(),
        )
    if templates:
        manifest["path_templates"] = {
            k: str(Path(v).resolve()) for k, v in templates.items()
        }
        manifest["template_reff_max"] = template_rmax
    if getattr(args, "calibration", None) is not None:
        manifest["calibration"] = args.calibration
    package_root = Path(__file__).resolve().parent
    sources = [
        p
        for root in (package_root,)
        for p in root.rglob("*.py")
        if not any(
            part.startswith(("audit_", "validation_runs", "outputs", "legacy", "tests"))
            for part in p.relative_to(package_root.parent).parts
        )
    ]
    manifest["source_sha256"] = hashlib.sha256(
        b"".join(
            str(p.relative_to(package_root.parent)).encode() + p.read_bytes()
            for p in sorted(sources)
        )
    ).hexdigest()
    write_json(outdir / "manifest.json", manifest)
    data = read_xafs(
        xafs,
        energy_col=args.energy_col,
        signal_col=args.signal_col,
        unit=args.energy_unit,
    )
    short_preedge = getattr(args, "allow_short_preedge", False)
    if settings.physics.calibrate_s02 and args.site is not None:
        raise ValueError(
            "Bulk S02 calibration retains every CIF absorber site and its original "
            "fraction; a single-site restriction would change the standard amplitude."
        )
    raw = prepare_raw(data, args.e0, allow_short_preedge=short_preedge)
    if templates:
        model = build_template_model(
            templates,
            raw.e0,
            settings,
            args.cache_dir,
            args.absorber,
            args.edge,
            template_rmax,
        )
    else:
        # A narrow calibration FT window is not a cap on structural neighbors.
        # Retrieve every candidate before identifying the complete first shell.
        model_settings = (
            replace(
                settings,
                pool_cap=100000,
                group_cap=100000,
                rmax_cap=max(settings.rmax_cap, 6.0),
            )
            if settings.physics.calibrate_s02
            else settings
        )
        model = build_model(
            cif,
            raw.e0,
            model_settings,
            args.cache_dir,
            args.absorber,
            args.edge,
            args.site,
        )
    manifest["absorber"] = model.absorber
    manifest["edge"] = model.edge
    calibration = getattr(args, "calibration", None)
    if calibration and (model.absorber, model.edge) != (
        calibration["absorber"],
        calibration["edge"],
    ):
        raise ValueError(
            "The calibrated S02 can only transfer to the same absorber and absorption edge."
        )
    if calibration and calibration.get("calibration_scope") != "first_shell":
        raise ValueError(
            "A first-shell S02 calibration record is required; old multi-shell "
            "calibrations must be recomputed."
        )
    if calibration:
        validate_calibration_parameterization(calibration)
    pp = run_preprocess(
        data,
        raw,
        model,
        settings,
        args.kmin,
        args.kmax,
        args.rmax,
        allow_short_preedge=short_preedge,
    )
    if settings.physics.calibrate_s02:
        write_json(outdir / "candidate_model.json", model.manifest())
        try:
            model, pp["rmax"], first_shell = restrict_first_shell(
                model,
                pp["group"],
                settings,
                pp["kmin"],
                pp["kmax"],
                requested_rmax=args.rmax,
            )
        except FirstShellCalibrationError as error:
            manifest.update(
                fit_scope="first_shell_calibration",
                calibration_scope="first_shell",
                calibration_failure=str(error),
                calibration_diagnostics=error.metadata,
            )
            write_json(outdir / "first_shell_diagnostics.json", error.metadata)
            write_json(outdir / "manifest.json", manifest)
            raise
        pp["calibration_selection"] = first_shell["calibration_selection"]
        manifest.update(first_shell)
    else:
        manifest["fit_scope"] = "multi_shell_target"
    write_json(outdir / "model.json", model.manifest())
    manifest["model_warnings"] = model.warnings
    write_json(outdir / "manifest.json", manifest)
    save_preprocess(pp, data, outdir, settings.rmin, args.plots)
    manifest["input_interpretation"] = data["meta"]
    if args.preprocess_only:
        write_json(outdir / "manifest.json", manifest)
        return dict(
            sample=manifest["sample"], status="preprocessed", outdir=str(outdir)
        )
    problem = FitProblem(
        pp["group"], model, settings, pp["kmin"], pp["kmax"], pp["rmax"]
    )
    print(
        f"[fit] N_idp={problem.n_idp:.2f}, max parameter groups={problem.max_groups}",
        flush=True,
    )
    fit = run_fit_workflow(problem)
    warnings = list(getattr(pp["group"], "ref_preprocessing_warnings", []))
    if templates and settings.physics.s02_source.startswith("assumed"):
        warnings.append(
            "S02 is assumed, not calibrated with an Fe reference; coordination uncertainties are conditional on this value."
        )
    if warnings:
        quality = fit["quality"]
        quality["numerical_status"] = quality["status"]
        quality["input_warnings"] = warnings
        quality["review"].extend(warnings)
        if quality["status"] == "accepted":
            quality["status"] = "review"
        quality["recommended"] = False
    manifest["total_seconds"] = time.perf_counter() - started
    result = save_report(problem, fit, pp, manifest, outdir, args.plots)
    write_json(outdir / "manifest.json", manifest)
    return dict(
        sample=manifest["sample"],
        status=result["quality"]["status"],
        R=result["R_factor"],
        chi2_reduced=result["chi2_reduced"],
        S02=result["S02"],
        S02_stderr=result["S02_stderr"],
        groups=len(result["groups"]),
        paths=len(result["paths"]),
        n_varys=result["n_varys"],
        n_idp=result["n_independent"],
        seconds=manifest["total_seconds"],
        outdir=str(outdir.resolve()),
    )
