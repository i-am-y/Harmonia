# -*- coding: utf-8 -*-
"""
Batched torch implementation of larch's EXAFS path equation (feffdat._calc_chi).

For a path ``j`` and a batch of ``B`` nonlinear-parameter candidates
``theta = (dr, sigma2, e0)``, ``chi_unit(j, theta)`` returns the UNIT-amplitude
chi(k) (degen = s02 = N = 1) on the model k-grid, shape ``(B, ikmax)``.  The real
per-path contribution is ``A_j * chi_unit`` with ``A_j = s02 * N_j``, which is why
the outer least-squares problem is linear in ``A``.

Numerics mirror larch exactly:
  * spline lookup of (pha, amp, rep, lam) at the e0-shifted wavenumber q, via a
    PPoly (searchsorted + Horner), reproducing larch's UnivariateSpline(s=0);
  * the |en| < SMALL_ENERGY clamp;
  * cchi[0] = 2*cchi[1] - cchi[2];
  * ei = third = fourth = 0 (never set by the GUI).
"""

from __future__ import annotations

from typing import List, Sequence

import numpy as np
import torch

from rlef._engine.constants import ETOK, SMALL_ENERGY
from rlef._engine.feffdat_reader import PathData, load_path_data


class _PathTensors:
    """Per-path GPU tensors: spline breakpoints + PPoly coefficients + reff."""

    def __init__(self, pd: PathData, device, dtype):
        self.reff = float(pd.reff)
        self.degen = float(pd.degen)
        self.order = int(pd.order)
        self.breaks = torch.as_tensor(pd.breaks, device=device, dtype=dtype)
        # coefs[name]: (order+1, n_intervals)
        self.coefs = {
            name: torch.as_tensor(pd.coefs[name], device=device, dtype=dtype)
            for name in ("pha", "amp", "rep", "lam")
        }
        self.n_intervals = self.breaks.shape[0] - 1

    def eval_all(self, q: torch.Tensor):
        """Evaluate pha, amp, rep, lam at q (any shape). Returns 4 tensors."""
        # interval index = searchsorted(breaks, q, right) - 1, clamped
        idx = torch.searchsorted(self.breaks, q.contiguous(), right=True) - 1
        idx = idx.clamp_(0, self.n_intervals - 1)
        dx = q - self.breaks[idx]
        out = []
        for name in ("pha", "amp", "rep", "lam"):
            c = self.coefs[name]  # (order+1, n_intervals)
            acc = c[0][idx]
            for m in range(1, self.order + 1):
                acc = acc * dx + c[m][idx]
            out.append(acc)
        return out  # pha, amp, rep, lam


class ForwardModel:
    """Holds per-path tensors on the chosen device and computes unit chi(k)."""

    def __init__(
        self,
        path_files: Sequence[str],
        kmod: np.ndarray,
        device: str = "cpu",
        dtype: torch.dtype = torch.float32,
        path_data: Sequence[PathData] = None,
    ):
        self.device = torch.device(device)
        self.dtype = dtype
        self.k = torch.as_tensor(
            np.asarray(kmod, dtype=np.float64), device=self.device, dtype=dtype
        )
        self.ikmax = int(self.k.shape[0])
        if path_data is None:
            path_data = [load_path_data(fp) for fp in path_files]
        self.path_files = list(path_files)
        self.paths: List[_PathTensors] = [
            _PathTensors(pd, self.device, dtype) for pd in path_data
        ]
        self.reff = np.array([p.reff for p in self.paths], dtype=np.float64)
        self.degen = np.array([p.degen for p in self.paths], dtype=np.float64)

    def n_paths(self) -> int:
        return len(self.paths)

    def chi_unit(self, path_index: int, theta: torch.Tensor) -> torch.Tensor:
        """Unit-amplitude chi(k) for one path over a batch of theta.

        theta: (B, 3) = (dr, sigma2, e0).  Returns (B, ikmax) real.
        """
        pt = self.paths[path_index]
        reff = pt.reff
        theta = theta.to(device=self.device, dtype=self.dtype)
        dr = theta[:, 0:1]  # (B,1)
        ss = theta[:, 1:2]
        e0 = theta[:, 2:3]

        k = self.k.view(1, -1)  # (1, ikmax)
        en = k * k - e0 * ETOK  # (B, ikmax)
        # larch: only if min|en| < SMALL_ENERGY, clamp points with
        # |en| < 1.5*SMALL_ENERGY up to +SMALL_ENERGY (avoids q==0 blow-up).
        if torch.abs(en).min() < SMALL_ENERGY:
            mask = torch.abs(en) < 1.5 * SMALL_ENERGY
            en = torch.where(mask, torch.full_like(en, SMALL_ENERGY), en)
        q = torch.sign(en) * torch.sqrt(torch.abs(en))  # (B, ikmax)

        pha, amp, rep, lam = pt.eval_all(q)

        # complex wavenumber (ei = 0)
        pp = torch.complex(rep, 1.0 / lam) ** 2  # (B, ikmax) complex
        p = torch.sqrt(pp)

        # xafs equation (third = fourth = ei = 0).  Note -2*pp*sigma2 is complex
        # (pp is complex), so it contributes to BOTH the real and imaginary parts
        # of the exponent; keep it as one complex exponent rather than splitting.
        exponent = (
            (-2.0 * reff * p.imag)
            - 2.0 * pp * ss
            + 1j * (2.0 * q * reff + pha + 2.0 * p * (dr - 2.0 * ss / reff))
        )
        cchi = torch.exp(exponent)
        cchi = amp * cchi / (q * (reff + dr) ** 2)  # unit degen*s02
        # cchi[:,0] = 2*cchi[:,1] - cchi[:,2]
        col0 = 2.0 * cchi[:, 1] - cchi[:, 2]
        cchi = torch.cat([col0.unsqueeze(1), cchi[:, 1:]], dim=1)

        chi = cchi.imag
        chi = torch.nan_to_num(chi, nan=0.0, posinf=0.0, neginf=0.0)
        return chi
