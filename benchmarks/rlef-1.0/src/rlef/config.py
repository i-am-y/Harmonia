"""Serializable configuration. One physical parameter definition for every stage."""

from dataclasses import asdict, dataclass, field
import math


@dataclass
class PhysicsConfig:
    s02: float = 0.85
    s02_bounds: tuple = (0.6, 0.999999)
    calibrate_s02: bool = False
    diagnostic: bool = False  # reduced template only for background selection
    s02_source: str = "assumed; coordination uncertainty excludes S02 calibration"
    amplitude: tuple = (0.5, 1.5)  # multiplier of CIF degeneracy, NOT absolute N
    dr: tuple = (-0.10, 0.10)  # Angstrom, independent path shift
    sigma2: tuple = (
        0.003,
        0.020,
    )  # user-specified room-temperature benchmark prior, not a universal constant
    de0: tuple = (-10.0, 10.0)  # eV; standard: by scattering element; target: by path
    temperature: float = 298.15
    idp_margin: float = 2.0

    def validate(self):
        if not 0.6 <= self.s02 < 1:
            raise ValueError("S02 must satisfy 0.6 <= S02 < 1.0.")
        if not 0.6 <= self.s02_bounds[0] < self.s02_bounds[1] < 1:
            raise ValueError("S02 fit bounds must remain inside [0.6, 1.0).")
        for name in ("amplitude", "dr", "sigma2", "de0"):
            lo, hi = getattr(self, name)
            if not all(math.isfinite(x) for x in (lo, hi)) or lo >= hi:
                raise ValueError(f"Invalid bounds for {name}: {(lo, hi)}")
        if self.sigma2[0] <= 0 or self.amplitude[0] < 0:
            raise ValueError("sigma2 must be positive and amplitudes non-negative.")
        if (
            not math.isfinite(self.idp_margin)
            or self.idp_margin < 1
            or not math.isfinite(self.temperature)
            or self.temperature <= 0
        ):
            raise ValueError("Invalid physical configuration.")

    def n_varys(self, paths, scatterer_count=None):
        if self.diagnostic:
            return 1 + 3 * paths
        if self.calibrate_s02:
            if scatterer_count is None:
                raise ValueError(
                    "Calibration parameter count needs its distinct scattering-element count."
                )
            return 1 + 2 * paths + scatterer_count
        return 4 * paths


@dataclass
class RLConfig:
    seed: int = 0
    meta_episodes: int = 64
    meta_horizon: int = 12
    refine_steps: int = 1536
    refine_horizon: int = 32
    rollout_steps: int = 256
    n_starts: int = 24
    polish_steps: int = 25
    final_candidates: int = 3
    hidden: int = 64


@dataclass
class Settings:
    physics: PhysicsConfig = field(default_factory=PhysicsConfig)
    rl: RLConfig = field(default_factory=RLConfig)
    kweights: tuple = (1, 2, 3)  # joint fit, identical in search and final fit
    dk: float = 1.0
    kmin_candidates: tuple = (2.0, 2.5, 3.0, 3.5)
    rbkg_candidates: tuple = (0.8, 1.0, 1.2)
    noise_threshold: float = 0.05
    kmax_cap: float = 15.0
    rmin: float = 1.0
    rmax_cap: float = 4.8
    cluster_radius: float = 6.0
    pool_cap: int = 64
    group_cap: int = 24
    ms_paths: bool = True
    max_nfev: int = 1500
    acceptable_r: float = 0.03
    max_relative_error: float = 1.0
    device: str = "cpu"

    def validate(self):
        self.physics.validate()
        if not self.kweights or any(w not in (1, 2, 3) for w in self.kweights):
            raise ValueError("kweights must contain 1, 2 and/or 3.")
        if not 0 < self.rmin < self.rmax_cap <= 6:
            raise ValueError("Require 0 < rmin < rmax <= 6 Angstrom.")
        if not self.rbkg_candidates or not self.kmin_candidates:
            raise ValueError("Preprocessing grids cannot be empty.")
        if any(
            v <= 0
            for v in (
                self.rl.meta_episodes,
                self.rl.refine_steps,
                self.rl.rollout_steps,
                self.rl.n_starts,
            )
        ):
            raise ValueError("RL budgets must be positive.")

        if self.rl.meta_episodes < 16 or self.rl.refine_steps <= self.rl.rollout_steps:
            raise ValueError(
                "Need >=16 meta episodes and more refinement steps than one rollout."
            )
        for name in (
            "meta_horizon",
            "refine_horizon",
            "polish_steps",
            "final_candidates",
            "hidden",
        ):
            if getattr(self.rl, name) < 1:
                raise ValueError(f"RL {name} must be positive.")
        if self.device not in ("cpu", "cuda"):
            raise ValueError("device must be cpu or cuda.")
        if not 0 < self.dk or not math.isfinite(self.dk):
            raise ValueError("dk must be finite and positive.")
        if self.pool_cap < 1 or self.group_cap < 1 or self.max_nfev < 1:
            raise ValueError("Path and optimizer budgets must be positive.")

    def as_dict(self):
        return asdict(self)
