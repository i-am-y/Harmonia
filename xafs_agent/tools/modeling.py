"""Explicit path grouping, preserving the legacy element model by default.

Settings are provided by the host, not new L1 tool arguments: trained tool
schemas remain unchanged. Multiple-scattering paths require explicit selection.
"""
from contextlib import contextmanager
from contextvars import ContextVar
from dataclasses import asdict, dataclass
import math
from pathlib import Path


@dataclass(frozen=True)
class ModelSettings:
    grouping: str = "element"
    shell_tolerance: float = 0.05
    multiple_scattering_paths: tuple[str, ...] = ()

    def __post_init__(self):
        if self.grouping not in {"element", "shell"}:
            raise ValueError("grouping must be element or shell")
        if not math.isfinite(self.shell_tolerance) or not 0 < self.shell_tolerance <= 0.2:
            raise ValueError("shell_tolerance must be in (0, 0.2] Angstrom")
        if any(Path(p).name != p or not p.startswith("feff") or not p.endswith(".dat")
               for p in self.multiple_scattering_paths):
            raise ValueError("Multiple-scattering selections must be FEFF basenames")


_SETTINGS = ContextVar("xafs_model_settings", default=ModelSettings())


@contextmanager
def model_settings(grouping="element", shell_tolerance=0.05, multiple_scattering_paths=()):
    settings = ModelSettings(grouping, shell_tolerance, tuple(multiple_scattering_paths))
    token = _SETTINGS.set(settings)
    try:
        yield settings
    finally:
        _SETTINGS.reset(token)


def current_settings():
    return _SETTINGS.get()


def group_paths(paths, settings):
    """Return group ids aligned with descriptors {element, reff, nleg, file}."""
    groups, assignments = [], []
    for path in paths:
        key = None
        if path["nleg"] <= 2:
            for i, group in enumerate(groups):
                if (group["type"] == "single" and group["element"] == path["element"]
                        and (settings.grouping == "element" or
                             abs(group["anchor"] - path["reff"]) <= settings.shell_tolerance)):
                    key = i
                    break
        if key is None:
            key = len(groups)
            groups.append({"type": "single" if path["nleg"] <= 2 else "multiple",
                           "element": path["element"], "anchor": path["reff"]})
        assignments.append(key)
    return assignments


def describe_model(settings, shell_meta, parameters):
    return {"settings": asdict(settings), "paths": shell_meta,
            "n_variables": sum(bool(p.vary and not p.expr) for p in parameters.values()),
            "parameters": {name: {"value": float(p.value), "vary": bool(p.vary),
                                   "expression": p.expr} for name, p in parameters.items()},
            "limitations": ["Groups are explicit parameter constraints, not evidence of identical disorder.",
                            "Multiple-scattering path scale and effective length are not coordination number and pair distance.",
                            "Shell grouping and explicit MS selection require validation for the material/model."]}


def parameter_diagnostics(result):
    import numpy as np
    parameters = getattr(result, "params", {})
    cov = getattr(result, "covar", None)
    floated = {n: p for n, p in parameters.items() if p.vary and not p.expr}
    correlations = []
    for name, p in floated.items():
        for other, value in (p.correl or {}).items():
            if name < other and math.isfinite(value) and abs(value) >= 0.95:
                correlations.append({"parameters": [name, other], "rho": float(value)})
    return {"covariance_finite": bool(cov is not None and np.isfinite(cov).all()),
            "missing_errors": [n for n, p in floated.items() if p.stderr is None
                               or not math.isfinite(p.stderr) or p.stderr < 0],
            "strong_correlations": correlations}
