# Scientific dependencies and acknowledgments

RLEF source is distributed under MIT. Third-party dependencies, FEFF executables
and system fonts remain subject to their own licenses. They are installed
separately and are not relicensed by RLEF's LICENSE file.

| Component | Role | Project |
|---|---|---|
| Larch / xraylarch | Preprocessing, FEFF path interpretation, final fitting and statistics | https://github.com/xraypy/xraylarch |
| FEFF6L | Scattering-path calculations | https://xraypy.github.io/xraylarch/xafs_feff.html |
| pymatgen | CIF structures, symmetry and FEFF input generation | https://pymatgen.org/ |
| xraydb | Absorption-edge information | https://xraypy.github.io/XrayDB/ |
| PyTorch | Differentiable screening and PPO | https://pytorch.org/ |
| NumPy / SciPy | Numerical arrays, interpolation and signal operations | https://numpy.org/ ; https://scipy.org/ |
| lmfit | Parameter representation | https://lmfit.github.io/lmfit-py/ |
| Matplotlib | Figures | https://matplotlib.org/ |

The differentiable path engine reimplements the Larch EXAFS path equation and
spline conventions. Agreement is a software consistency requirement, not an
independent physical validation of the model. Use the citation instructions of
the actual versions of these dependencies when reporting results.

Arial is a user-installed font, not a bundled asset. The illustrative FCC CIF
and synthetic-input generator in `examples/` were created for this repository;
no beamline dataset or third-party experimental spectrum is redistributed.
