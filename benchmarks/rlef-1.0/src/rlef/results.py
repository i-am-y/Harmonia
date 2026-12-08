"""Lightweight saved results: inspect or replot without running a fit."""

from dataclasses import dataclass
from pathlib import Path
import json


@dataclass(frozen=True)
class FitResult:
    output_dir: Path
    data: dict

    @property
    def s02(self) -> float:
        return self.data["S02"]

    @property
    def s02_stderr(self) -> float | None:
        return self.data["S02_stderr"]

    @property
    def status(self) -> str:
        return self.data["quality"]["status"]

    @property
    def parameters(self) -> list[dict]:
        """One row per FEFF path, including errors, units and parameter bindings."""
        return self.data["paths"]

    @property
    def r_factor(self) -> float:
        return self.data["R_factor"]

    def plot(self, *, output_dir=None, options=None):
        """Export publication figures using the saved full curves."""
        from .plotting import plot_result

        return plot_result(self, output_dir=output_dir, options=options)


def load_result(path) -> FitResult:
    path = Path(path).expanduser().resolve()
    if path.is_dir():
        path = path / "result.json"
    return FitResult(path.parent, json.loads(path.read_text(encoding="utf-8")))


@dataclass(frozen=True)
class BatchResult:
    output_dir: Path
    rows: list[dict]
    calibration: dict

    @property
    def s02(self) -> float | None:
        return self.calibration.get("S02")

    @property
    def exit_code(self) -> int:
        return int(any(r["status"] in ("error", "failed") for r in self.rows))

    @property
    def results(self) -> list[FitResult]:
        return [
            load_result(r["outdir"])
            for r in self.rows
            if (Path(r["outdir"]) / "result.json").exists()
        ]

    @property
    def index(self) -> Path:
        return self.output_dir / "index.html"
