# Examples

- `single_fit.py`: fit your own measured spectrum and CIF with a supplied S₀².
- `two_step.py`: calibrate a standard and fit its same-edge cohort, with outputs outside input folders.
- `generate_demo.py`: generate explicitly synthetic μ(E) and an illustrative FCC Cu CIF for input/preprocessing checks.
- `check_forward.py`: run a small FEFF/Larch/torch forward-spectrum agreement check; no RL training.

```bash
python examples/generate_demo.py --out demo-input
python examples/single_fit.py --help
python examples/two_step.py --help
```

The generated signal is an analytic damped oscillation, not a FEFF-calculated
or experimental standard. A full fit to it is not a structural-recovery
benchmark. For scientific fitting, supply your measured spectrum, justified
structure/coordination choices and calibration. Use a new output folder for
each run.
