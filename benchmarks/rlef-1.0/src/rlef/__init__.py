"""RLEF: physically constrained EXAFS fitting with local reinforcement learning."""

__version__ = "1.0"

from .config import Settings, PhysicsConfig, RLConfig
from .options import InputOptions, PlotOptions, default_cache_dir
from .results import FitResult, BatchResult, load_result
from .api import fit, calibrate_s02, fit_two_step, fit_templates


def plot_result(result, *, output_dir=None, options=None):
    """Export saved fits without rerunning FEFF or reinforcement learning."""
    from .plotting import plot_result as render

    return render(result, output_dir=output_dir, options=options)


__all__ = [
    "fit",
    "fit_templates",
    "calibrate_s02",
    "fit_two_step",
    "load_result",
    "plot_result",
    "Settings",
    "PhysicsConfig",
    "RLConfig",
    "InputOptions",
    "PlotOptions",
    "FitResult",
    "BatchResult",
    "default_cache_dir",
]
