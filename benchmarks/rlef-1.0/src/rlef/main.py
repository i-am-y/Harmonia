"""CLI: automatic preprocessing + physical model + hierarchical reinforcement learning."""

import argparse
from pathlib import Path
import sys

from .options import default_cache_dir


def parser():
    ap = argparse.ArgumentParser(prog="rlef", description=__doc__)
    from . import __version__
    ap.add_argument("--version", action="version", version=f"RLEF {__version__}")
    ap.add_argument("--check-install", action="store_true", help="Check dependencies, FEFF, font and requested device; no fitting.")
    ap.add_argument("--font-family", default="Arial", help="Explicit figure font; use DejaVu Sans on systems without Arial.")
    ap.add_argument("--plot-dpi", type=int, default=600, help="Raster figure resolution.")
    ap.add_argument("--xafs")
    ap.add_argument("--cif")
    ap.add_argument("--batch", type=Path)
    ap.add_argument(
        "--two-step",
        action="store_true",
        help="Calibrate only the standard's first shell, then fit its same-edge cohort.",
    )
    ap.add_argument(
        "--reference",
        type=Path,
        help="Standard folder containing one spectrum and CIF.",
    )
    ap.add_argument(
        "--calibrate-s02",
        action="store_true",
        help="First-shell S02 calibration with complete CIF coordination fixed.",
    )
    ap.add_argument(
        "--calibration-rmax",
        type=float,
        default=None,
        help="Optional first-shell FT upper limit; must exclude higher-shell peaks.",
    )
    ap.add_argument(
        "--in-place",
        action="store_true",
        help="Write fit_results/RUN inside each sample folder.",
    )
    ap.add_argument("--run-name", help="Name of a new result run.")
    ap.add_argument(
        "--workers",
        type=int,
        default=1,
        help="Separate processes for stage-2 spectra; 1 to 4.",
    )
    ap.add_argument("--outdir", type=Path)
    ap.add_argument(
        "--cache-dir",
        type=Path,
        default=default_cache_dir(),
    )
    ap.add_argument("--absorber")
    ap.add_argument("--edge", default="auto")
    ap.add_argument("--site", type=int)
    ap.add_argument("--energy-col")
    ap.add_argument("--signal-col")
    ap.add_argument("--energy-unit", default="auto", choices=["auto", "eV", "keV"])
    ap.add_argument("--e0", type=float)
    ap.add_argument("--kmin", type=float)
    ap.add_argument("--kmax", type=float)
    ap.add_argument("--rmax", type=float)
    ap.add_argument("--s02", type=float, default=0.85)
    ap.add_argument(
        "--s02-source",
        default="assumed; coordination uncertainty excludes S02 calibration",
    )
    ap.add_argument("--sigma2-min", type=float, default=0.003)
    ap.add_argument("--sigma2-max", type=float, default=0.020)
    ap.add_argument("--dr-bound", type=float, default=0.10)
    ap.add_argument("--de0-bound", type=float, default=10.0)
    ap.add_argument("--amplitude-min", type=float, default=0.5)
    ap.add_argument("--amplitude-max", type=float, default=1.5)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--quick", action="store_true")
    ap.add_argument("--meta-episodes", type=int)
    ap.add_argument("--refine-steps", type=int)
    ap.add_argument("--no-ms", action="store_true")
    ap.add_argument("--device", default="cpu", choices=["cpu", "cuda"])
    ap.add_argument("--preprocess-only", action="store_true")
    return ap


def make_settings(args):
    from rlef.config import Settings

    cfg = Settings()
    cfg.physics.s02 = args.s02
    cfg.physics.calibrate_s02 = args.calibrate_s02
    cfg.physics.s02_source = args.s02_source
    if args.calibrate_s02:
        cfg.physics.s02_source = (
            "First-shell structural standard; CIF coordination fixed"
        )
    cfg.physics.sigma2 = (args.sigma2_min, args.sigma2_max)
    cfg.physics.dr = (-args.dr_bound, args.dr_bound)
    cfg.physics.de0 = (-args.de0_bound, args.de0_bound)
    cfg.physics.amplitude = (args.amplitude_min, args.amplitude_max)
    cfg.rl.seed = args.seed
    cfg.ms_paths = not args.no_ms
    cfg.device = args.device
    if args.rmax is not None:
        cfg.rmax_cap = args.rmax
    if args.quick:
        cfg.rl.meta_episodes = 24
        cfg.rl.refine_steps = 512
        cfg.rl.rollout_steps = 128
        cfg.rl.n_starts = 12
        cfg.rl.polish_steps = 15
        cfg.rl.final_candidates = 2
    if args.meta_episodes is not None:
        cfg.rl.meta_episodes = args.meta_episodes
    if args.refine_steps is not None:
        cfg.rl.refine_steps = args.refine_steps
    if cfg.rl.meta_episodes < 16 or cfg.rl.refine_steps <= cfg.rl.rollout_steps:
        raise ValueError(
            "Need >=16 meta episodes and more refinement steps than one rollout so updated policies are used."
        )
    cfg.validate()
    return cfg


from .workflow import run_sample


def main(argv=None):
    args = parser().parse_args(argv)
    from .options import PlotOptions

    args.plots = PlotOptions(font_family=args.font_family, dpi=args.plot_dpi)
    if args.check_install:
        from .doctor import check_install
        return check_install(font_family=args.font_family, device=args.device)
    args.plots.validate()
    if args.batch is None and not (args.xafs and args.cif):
        parser().error("Supply --xafs and --cif, or --batch TEST_DIRECTORY.")
    from rlef.runtime import initialize

    initialize()
    from datetime import datetime
    from rlef.fitting.report import write_json, table

    settings = make_settings(args)
    if args.two_step:
        from rlef.two_step import run_two_step

        return run_two_step(args, settings).exit_code
    if args.calibrate_s02 and args.calibration_rmax is not None:
        args.rmax = args.calibration_rmax
        settings.rmax_cap = args.calibration_rmax
    root = args.outdir or Path.cwd() / "rlef_results" / datetime.now().strftime(
        "%Y%m%d_%H%M%S"
    )
    if args.batch is not None:
        samples = []
        if not args.batch.is_dir():
            raise ValueError(f"Batch directory does not exist: {args.batch}")
        from rlef.two_step import discover_samples

        for spectrum, cif, folder in discover_samples(args.batch):
            samples.append(
                (spectrum, cif, root / folder.relative_to(args.batch.resolve()))
            )
        if not samples:
            raise ValueError("No sample subdirectories found.")
    else:
        samples = [(Path(args.xafs), Path(args.cif), root)]
    # Refuse before writing any batch summary or failure file into an old run.
    occupied = [
        out
        for _, _, out in samples
        if any(
            (out / name).exists()
            for name in ("manifest.json", "result.json", "failure.json")
        )
    ]
    if occupied or (root / "batch_summary.json").exists():
        raise ValueError(
            f"Output contains an existing run; choose a new --outdir: {occupied or [root]}"
        )
    results = []
    for xafs, cif, outdir in samples:
        print(f"\n[sample] {xafs.stem}", flush=True)
        try:
            row = run_sample(xafs, cif, args, settings, outdir)
        except KeyboardInterrupt:
            raise
        except Exception as exc:
            import traceback

            outdir.mkdir(parents=True, exist_ok=True)
            failure = dict(
                sample=xafs.stem,
                status="error",
                error=f"{type(exc).__name__}: {exc}",
                traceback=traceback.format_exc(),
            )
            write_json(outdir / "failure.json", failure)
            row = dict(
                sample=xafs.stem,
                status="error",
                outdir=str(outdir),
                error=failure["error"],
            )
        results.append(row)
        print(f"[result] {row}", flush=True)
        if args.batch:
            write_json(root / "batch_summary.json", results)
            keys = list(dict.fromkeys(key for result in results for key in result))
            table(
                root / "batch_summary.csv",
                [{key: r.get(key) for key in keys} for r in results],
            )
    return 1 if any(r["status"] in ("error", "failed") for r in results) else 0


if __name__ == "__main__":
    raise SystemExit(main())
