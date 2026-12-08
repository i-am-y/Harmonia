"""Fit your own spectrum and CIF using an explicitly supplied S02."""
import argparse
from pathlib import Path
import rlef


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("spectrum", type=Path)
    parser.add_argument("cif", type=Path)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--absorber", required=True)
    parser.add_argument("--s02", type=float, required=True)
    parser.add_argument("--s02-source", default="User-supplied; document calibration provenance")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--font-family", default="Arial")
    args = parser.parse_args()
    cfg = rlef.Settings()
    cfg.device = args.device
    cfg.physics.s02 = args.s02
    cfg.physics.s02_source = args.s02_source
    result = rlef.fit(args.spectrum, args.cif, output_dir=args.out, config=cfg,
                      inputs=rlef.InputOptions(absorber=args.absorber),
                      plots=rlef.PlotOptions(font_family=args.font_family))
    print(f"status={result.status}; RF={result.r_factor:.6g}")
    print(result.output_dir / "report.html")


if __name__ == "__main__":
    main()
