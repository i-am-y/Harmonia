"""Small FEFF/Larch/torch agreement check; no fitting or RL training."""
from pathlib import Path
import argparse
import json
import numpy as np
import torch
from larch.xafs import feffpath, path2chi
from rlef._engine.feff_io import cif_to_feff_inp, run_feff
from rlef._engine.forward_model import ForwardModel
from rlef.runtime import initialize


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--out", type=Path, required=True, help="A new directory for the small calculation.")
    parser.add_argument("--device", choices=["cpu", "cuda"], default="cpu")
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=False)
    initialize()
    cif = Path(__file__).parent / "data/copper_fcc.cif"
    work = args.out / "feff"
    cif_to_feff_inp(str(cif), work, absorber_index=0, edge="K", cluster_radius=4.5)
    paths = sorted([p for p in run_feff(work) if p.type == "SS"], key=lambda p: p.reff)[:2]
    if len(paths) != 2:
        raise RuntimeError("Expected at least two single-scattering paths in the illustrative FCC cell.")
    k = np.arange(0., 15.05, .05)
    cases = np.array([[0., .005, 0.], [.01, .007, 2.], [-.02, .004, -3.]])
    model = ForwardModel([p.filepath for p in paths], k, device=args.device, dtype=torch.float64)
    records = []
    for j, spec in enumerate(paths):
        actual = model.chi_unit(j, torch.tensor(cases, dtype=torch.float64, device=args.device)).detach().cpu().numpy()
        for i, (dr, sigma2, e0) in enumerate(cases):
            path = feffpath(spec.filepath, s02=1.0 / spec.degen, deltar=dr, sigma2=sigma2, e0=e0)
            path2chi(path, k=k)
            expected = np.asarray(path.chi)
            difference = float(np.max(np.abs(actual[i] - expected)))
            np.testing.assert_allclose(actual[i], expected, rtol=2e-6, atol=1e-8)
            records.append(dict(path=j, reff_A=spec.reff, dR_A=float(dr), sigma2_A2=float(sigma2),
                                deltaE0_eV=float(e0), maximum_absolute_difference=difference))
    payload = dict(status="passed", device=args.device, path_count=2, parameter_cases=3,
                   forward_vectors=6, k_points=len(k), records=records,
                   scope="Numerical agreement with Larch for illustrative FEFF paths, not structural recovery or a model-comparison benchmark.")
    (args.out / "forward_check.json").write_text(json.dumps(payload, indent=2), encoding="utf-8")
    print(json.dumps(payload, indent=2))


if __name__ == "__main__":
    main()
