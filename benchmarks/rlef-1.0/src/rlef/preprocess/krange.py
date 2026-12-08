"""Automatic range proposals. Window exploration is not structural model selection."""

import numpy as np
from scipy.signal import find_peaks
from larch import Group
from larch.xafs import xftf


def transform(group, kmin, kmax, dk=1.0, kweight=2):
    g = Group(k=np.asarray(group.k).copy(), chi=np.asarray(group.chi).copy())
    xftf(g, kmin=kmin, kmax=kmax, dk=dk, kweight=kweight, window="hanning", rmax_out=30)
    return g


def auto_kmax(group, settings):
    upper = min(float(group.k[-1]) - 0.3, settings.kmax_cap)
    if upper < min(settings.kmin_candidates) + 3:
        raise ValueError("Spectrum is too short for a constrained EXAFS fit.")
    start = min(6.0, np.floor(upper * 2) / 2)
    candidates = np.arange(start, upper + 0.001, 0.5)
    if len(candidates) == 0:
        raise ValueError("No usable kmax candidates.")
    curve, crossings = [], 0
    chosen = float(candidates[-1])
    for kmax in candidates:
        g = transform(group, min(settings.kmin_candidates), kmax, settings.dk)
        noise_mask = (g.r >= 15) & (g.r <= 25)
        signal_mask = (g.r >= settings.rmin) & (g.r <= settings.rmax_cap)
        noise = np.sqrt(
            np.mean((g.chir_re[noise_mask] ** 2 + g.chir_im[noise_mask] ** 2) / 2)
        )
        ratio = float(noise / max(np.max(g.chir_mag[signal_mask]), 1e-15))
        curve.append(dict(kmax=float(kmax), relative_noise=ratio))
        crossings = crossings + 1 if ratio > settings.noise_threshold else 0
        if crossings >= 2:
            chosen = float(max(candidates[0], kmax - 1.0))
            break
    return dict(
        kmax=chosen,
        curve=curve,
        noise_window=[15, 25],
        warning=(
            "No candidate meets noise threshold"
            if all(c["relative_noise"] > settings.noise_threshold for c in curve)
            else None
        ),
    )


def propose_rmax(group, settings, kmin, kmax):
    g = transform(group, kmin, kmax, settings.dk)
    mask = (g.r >= settings.rmin + 0.1) & (g.r <= settings.rmax_cap)
    rr, yy = g.r[mask], g.chir_mag[mask]
    peaks, _ = find_peaks(
        yy,
        height=0.08 * max(yy),
        prominence=0.03 * max(yy),
        distance=max(1, int(0.35 / (rr[1] - rr[0]))),
    )
    positions = rr[peaks]
    rmax = (
        min(settings.rmax_cap, max(3.0, float(positions[-1]) + 0.4))
        if len(peaks)
        else min(3.0, settings.rmax_cap)
    )
    return float(rmax), positions.tolist()
