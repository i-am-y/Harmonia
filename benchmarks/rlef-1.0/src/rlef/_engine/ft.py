# -*- coding: utf-8 -*-
"""
Forward Fourier transform to R-space, matching larch feffit's ``fftf`` + the
R-window slice used in ``_residual`` (fitspace='r').

larch does, for a chi(k) sampled on the model grid ``k_ = kstep*arange(nfft)``:

    cx   = chi * kwin[:len(chi)] * k_[:len(chi)]**kweight
    chir = xftf_fast(cx) = (kstep/sqrt(pi)) * fft(zeropad(cx, nfft))[:nfft/2]
    resid_vector = realimag(chir[irmin:irmax] / eps_r)

where ``realimag`` interleaves [re0, im0, re1, im1, ...].

Two deliberate simplifications that are provably exact for the R-factor:
  * We DROP the ``kstep/sqrt(pi)`` scale and ``eps_r`` (a scalar for a single
    kweight): both cancel in R = ||D - M A||^2 / ||D||^2 (A* is scale-invariant).
  * We use ``rfft`` instead of ``fft``; for real input and ``irmax <= nfft/2``
    the sliced bins are identical.

``kwin`` is built on the FULL ``kstep*arange(nfft)`` grid and then sliced to the
model length, exactly as larch indexes it.
"""

from __future__ import annotations

import numpy as np
import torch

from larch.xafs.xafsft import ftwindow

from rlef._engine.constants import KSTEP, NFFT, RSTEP


class RSpaceTransform:
    """Precomputes kwin, k^kweight, and the R-window indices for a fit window,
    then maps chi(k) batches -> stacked [Re, Im] R-space vectors."""

    def __init__(
        self,
        ikmax: int,
        kmin: float,
        kmax: float,
        kweight: int,
        dk: float,
        rmin: float,
        rmax: float,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
        window: str = "hanning",
    ):
        self.ikmax = int(ikmax)
        self.device = torch.device(device)
        self.dtype = dtype
        self.kweight = int(kweight)

        # full-grid window, then slice (matches larch's kwin[:len(chi)])
        kfull = KSTEP * np.arange(NFFT)
        kwin_full = ftwindow(kfull, xmin=kmin, xmax=kmax, dx=dk, window=window)
        kwin = kwin_full[: self.ikmax]
        kpow = (KSTEP * np.arange(self.ikmax)) ** self.kweight

        self.kwin = torch.as_tensor(kwin, device=self.device, dtype=dtype)
        self.kpow = torch.as_tensor(kpow, device=self.device, dtype=dtype)
        self._premul = self.kwin * self.kpow  # (ikmax,)

        # R-window bin indices (larch _residual)
        self.irmin = int(max(0, 0.01 + rmin / RSTEP))
        self.irmax = int(min(NFFT / 2, 0.01 + rmax / RSTEP))
        self.nr = self.irmax - self.irmin
        self.r = RSTEP * np.arange(self.irmin, self.irmax)

    def to_R(self, chi: torch.Tensor) -> torch.Tensor:
        """chi: (..., ikmax) real -> (..., 2*nr) stacked [Re | Im]."""
        cx = chi * self._premul  # broadcast (...,ikmax)
        spec = torch.fft.rfft(cx, n=NFFT, dim=-1)  # (..., nfft/2+1) complex
        win = spec[..., self.irmin : self.irmax]  # (..., nr)
        return torch.cat([win.real, win.imag], dim=-1)  # (..., 2*nr)
