# -*- coding: utf-8 -*-
"""
Constants and configuration dataclasses shared across REF.

The numerical constants here MUST agree with the installed larch, otherwise the
fast screener will not reproduce ``feffit``'s R-factor.  We import larch's own
``ETOK`` directly. Tests compare the forward model with that installed Larch,
rather than rejecting a compatible SciPy CODATA constant update at import time.
"""

from __future__ import annotations

import math

# --- larch's constant, imported and pinned ---------------------------------
# ETOK converts photo-electron energy (eV) to wavenumber^2:  k^2 = energy * ETOK.
# larch defines KTOE = 1e20 * hbar^2 / (2 m_e e) = 3.8099819442818976 and
# ETOK = 1/KTOE.  We import it rather than redefine it, then sanity-check.
from larch.xafs.xafsutils import ETOK as _LARCH_ETOK  # type: ignore

ETOK: float = float(_LARCH_ETOK)
# Follow the installed Larch/SciPy CODATA value. Numerical tests, rather than a
# hardcoded decimal equality, verify compatibility after dependency upgrades.
if not math.isfinite(ETOK) or ETOK <= 0:
    raise ValueError("Larch returned an invalid energy/wavenumber constant.")

# --- Fourier-transform grid (larch feffit defaults; do not change) ----------
KSTEP: float = 0.05  # delta-k of the uniform model grid, Ang^-1
NFFT: int = 2048  # FT zero-pad length
RSTEP: float = math.pi / (KSTEP * NFFT)  # delta-R of the FT output grid
SMALL_ENERGY: float = 1.0e-6  # larch's |en| clamp in _calc_chi

# feff6l keywords that survive the FEFF8 -> feff6l trim (see io/feff_io.py).
FEFF6L_ALLOWED = frozenset(
    {"TITLE", "HOLE", "NOHOLE", "CONTROL", "PRINT", "POTENTIALS", "ATOMS", "END"}
)

# EXAFS absorption edge -> FEFF ihole index.
EDGE_TO_HOLE = {
    "K": 1,
    "L1": 2,
    "L2": 3,
    "L3": 4,
    "M1": 5,
    "M2": 6,
    "M3": 7,
    "M4": 8,
    "M5": 9,
}
