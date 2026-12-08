"""Portable input, output and publication figure options."""

from dataclasses import dataclass, field
from pathlib import Path
import math
import os


def default_cache_dir() -> Path:
    """FEFF cache outside the installed package; override with RLEF_CACHE_DIR."""
    if os.environ.get("RLEF_CACHE_DIR"):
        return Path(os.environ["RLEF_CACHE_DIR"]).expanduser().resolve()
    base = Path(os.environ.get("LOCALAPPDATA", Path.home() / ".cache"))
    return base / "rlef" / "cache" / "feff"


@dataclass(frozen=True)
class PlotOptions:
    """Arial figures, vector PDF/SVG and 600 dpi PNG by default."""

    font_family: str = "Arial"
    dpi: int = 600
    formats: tuple[str, ...] = ("png", "pdf", "svg")
    width: float = 7.2  # inches, two-column figure

    def validate(self):
        if self.dpi < 72 or not math.isfinite(self.width) or self.width < 4:
            raise ValueError("Require dpi >= 72 and figure width >= 4 inches.")
        if not self.formats or any(
            f not in ("png", "pdf", "svg", "tiff") for f in self.formats
        ):
            raise ValueError("Figure formats: png, pdf, svg, tiff.")
        from matplotlib.font_manager import findfont

        # A missing requested font must not silently turn into DejaVu Sans.
        findfont(self.font_family, fallback_to_default=False)


@dataclass
class InputOptions:
    """None selects an automatic energy edge or fitting window."""

    absorber: str | None = None
    edge: str = "auto"
    site: int | None = None
    energy_col: str | int | None = None
    signal_col: str | int | None = None
    energy_unit: str = "auto"
    e0: float | None = None
    kmin: float | None = None
    kmax: float | None = None
    rmax: float | None = None
    allow_short_preedge: bool = False

    def validate(self):
        if not isinstance(self.allow_short_preedge, bool):
            raise ValueError("allow_short_preedge must be boolean.")
        if self.energy_unit not in ("auto", "eV", "keV"):
            raise ValueError("energy_unit must be auto, eV or keV.")
        for name in ("e0", "kmin", "kmax", "rmax"):
            value = getattr(self, name)
            if value is not None and (not math.isfinite(value) or value < 0):
                raise ValueError(f"{name} must be finite and nonnegative.")
        if self.rmax is not None and not 0 < self.rmax <= 6:
            raise ValueError("R fitting cannot exceed 6 Angstrom.")
        if (
            self.kmin is not None
            and self.kmax is not None
            and self.kmax - self.kmin < 3
        ):
            raise ValueError("Need at least 3 inverse Angstrom of k range.")


@dataclass
class RunOptions(InputOptions):
    """Internal workflow options shared by API and workers."""

    cache_dir: Path = field(default_factory=default_cache_dir)
    plots: PlotOptions = field(default_factory=PlotOptions)
    preprocess_only: bool = False
    calibration: dict | None = None
    batch: Path | None = None
    reference: Path | None = None
    outdir: Path | None = None
    in_place: bool = True
    run_name: str | None = None
    workers: int = 1
    calibration_rmax: float | None = None
