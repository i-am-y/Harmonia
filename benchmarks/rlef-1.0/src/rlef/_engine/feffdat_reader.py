# -*- coding: utf-8 -*-
"""
Read a feffNNNN.dat file's FEFF arrays and pre-compute spline coefficients for
the GPU forward model.

We do NOT re-parse the .dat text.  Instead we call larch's ``feffpath`` and pull
the arrays off ``path._feffdat`` (``k, pha, amp, rep, lam, reff, degen``), which
guarantees byte-for-byte agreement with what ``_calc_chi`` uses:

    fdat.pha = real_phc + pha_feff
    fdat.amp = mag_feff * red_fact

larch interpolates these with ``UnivariateSpline(fdat.k, arr, s=0)`` (an
interpolating cubic).  We convert each spline to piecewise-polynomial (PPoly)
form so the same cubic can be evaluated on the GPU by searchsorted + Horner.

``ppoly_eval_numpy`` is a pure-numpy reference implementation of that evaluation
(used by the unit tests to prove the GPU path matches scipy exactly).
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Dict
from functools import lru_cache

import numpy as np
from scipy.interpolate import PPoly, UnivariateSpline

from larch.xafs import feffpath

_ARRAYS = ("pha", "amp", "rep", "lam")


@dataclass
class PathData:
    """Everything the screener needs about one path, on the CPU as numpy.

    ``breaks`` are the shared spline breakpoints (all four arrays share the same
    knots because they share ``fdat.k``).  ``coefs[name]`` has shape
    ``(order+1, n_intervals)`` in PPoly's convention: on interval
    ``[breaks[i], breaks[i+1]]`` the value is
    ``sum_m coefs[m, i] * (x - breaks[i])**(order - m)``.
    """

    filepath: str
    reff: float
    degen: float
    nleg: int
    fdat_k: np.ndarray  # native FEFF k grid (for reference/tests)
    breaks: np.ndarray  # (nb,) spline breakpoints
    coefs: Dict[str, np.ndarray]  # name -> (order+1, nb-1)
    order: int  # spline order (3 for cubic)


@lru_cache(maxsize=512)
def load_path_data(filepath: str) -> PathData:
    """Build a PathData (with PPoly coefficients) for one feffNNNN.dat file."""
    po = feffpath(filepath)
    fdat = po._feffdat
    k = np.asarray(fdat.k, dtype=np.float64)

    arrays = {
        "pha": np.asarray(fdat.pha, dtype=np.float64),
        "amp": np.asarray(fdat.amp, dtype=np.float64),
        "rep": np.asarray(fdat.rep, dtype=np.float64),
        "lam": np.asarray(fdat.lam, dtype=np.float64),
    }

    breaks = None
    order = None
    coefs: Dict[str, np.ndarray] = {}
    for name in _ARRAYS:
        spl = UnivariateSpline(k, arrays[name], s=0)
        pp = PPoly.from_spline(spl._eval_args)  # _eval_args == (t, c, k)
        if breaks is None:
            breaks = np.ascontiguousarray(pp.x, dtype=np.float64)
            order = pp.c.shape[0] - 1
        else:
            # All four share fdat.k, so knots must be identical.
            if pp.x.shape != breaks.shape or not np.allclose(pp.x, breaks):
                raise RuntimeError(
                    f"spline breakpoints differ across arrays for {filepath}"
                )
        coefs[name] = np.ascontiguousarray(pp.c, dtype=np.float64)

    return PathData(
        filepath=filepath,
        reff=float(fdat.reff),
        degen=float(po.degen),
        nleg=int(po.nleg),
        fdat_k=k,
        breaks=breaks,
        coefs=coefs,
        order=int(order),
    )


def ppoly_eval_numpy(
    breaks: np.ndarray, coefs: np.ndarray, q: np.ndarray, extrapolate: bool = True
) -> np.ndarray:
    """Pure-numpy PPoly evaluation matching scipy's ``PPoly.__call__``.

    Reference for the GPU searchsorted+Horner path.  With ``extrapolate=True``,
    query points outside ``[breaks[0], breaks[-1]]`` use the first/last interval
    polynomial (scipy's behaviour).
    """
    q = np.asarray(q, dtype=np.float64)
    nintervals = breaks.shape[0] - 1
    # interval index: last i with breaks[i] <= q  ->  searchsorted(side=right)-1
    idx = np.searchsorted(breaks, q, side="right") - 1
    idx = np.clip(idx, 0, nintervals - 1)
    dx = q - breaks[idx]
    order = coefs.shape[0] - 1
    # Horner over powers (order .. 0); coefs[0] multiplies dx**order.
    out = coefs[0, idx]
    for m in range(1, order + 1):
        out = out * dx + coefs[m, idx]
    return out
