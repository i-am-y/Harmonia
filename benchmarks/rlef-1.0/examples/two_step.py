"""Calibrate one standard and fit its same-absorber, same-edge cohort."""
import argparse
from pathlib import Path
import rlef


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("data_dir", type=Path)
    parser.add_argument("--reference", type=Path, required=True)
    parser.add_argument("--out", type=Path, required=True)
    parser.add_argument("--workers", type=int, default=1)
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    parser.add_argument("--font-family", default="Arial")
    args = parser.parse_args()
    cfg = rlef.Settings()
    cfg.device = args.device
    result = rlef.fit_two_step(args.data_dir, reference=args.reference,
                               output_dir=args.out, in_place=False,
                               workers=args.workers, config=cfg,
                               plots=rlef.PlotOptions(font_family=args.font_family))
    print(f"S02={result.s02}; index={result.index}")
    return result.exit_code


if __name__ == "__main__":
    raise SystemExit(main())
