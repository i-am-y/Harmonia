"""Create clearly synthetic input for checking file reading and preprocessing.

This analytic oscillation is NOT a FEFF-generated spectrum or an experimental
standard. It must not be used to claim recovery of true structural parameters.
"""
from pathlib import Path
import argparse
import shutil
import numpy as np


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, default=Path("demo-input"))
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    energy = np.linspace(8700, 10000, 901)
    k = np.sqrt(np.maximum(energy - 8979, 0) / 3.81)
    edge = (1 + np.tanh((energy - 8979) / 4)) / 2
    chi = 0.06 * np.exp(-0.006 * k**2) * np.sin(2 * 2.55 * k) / (1 + 0.2 * k)
    mu = 0.2 + 0.00003 * (energy - 8979) + edge * (1 + chi)
    mu += np.random.default_rng(0).normal(0, 0.001, len(energy))
    np.savetxt(args.out / "synthetic_mu.csv", np.column_stack([energy, mu]),
               delimiter=",", header="energy_eV,mu", comments="", fmt="%.9g")
    shutil.copy2(Path(__file__).parent / "data/copper_fcc.cif", args.out / "copper_fcc.cif")
    print(f"Synthetic input written to {args.out.resolve()}")


if __name__ == "__main__":
    main()
