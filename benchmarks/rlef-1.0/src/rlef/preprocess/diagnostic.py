"""Low-dimensional background diagnostic and reusable numerical fitting backend.

The shared-parameter template here is used ONLY to rank preprocessing settings.
Final per-path parameters are defined in fit/physics.py, never taken from this
diagnostic. Common transforms, sampling and objective verification live here.
"""

from dataclasses import dataclass
import hashlib
import math
import numpy as np
import torch
from lmfit import Parameters
from larch.xafs import feffit_dataset, feffit_transform, feffpath, feffit, feffit_report
from larch.fitting import param, param_group
from rlef._engine.constants import KSTEP
from rlef._engine.forward_model import ForwardModel
from rlef._engine.ft import RSpaceTransform


@dataclass
class Candidate:
    subset: tuple
    x: np.ndarray
    r: float
    score: float
    origin: str = "screen"


class DiagnosticFitProblem:
    def __init__(self, group, model, settings, kmin, kmax, rmax, rmin=None):
        self.group, self.model, self.settings = group, model, settings
        self.physical = settings.physics
        self.kmin, self.kmax = float(kmin), float(kmax)
        self.rmin, self.rmax = float(settings.rmin if rmin is None else rmin), float(
            rmax
        )
        if self.kmax - self.kmin < 3 or not 0 <= self.rmin < self.rmax <= 6:
            raise ValueError("Insufficient k/R fitting range.")
        self.n_idp = 1 + 2 * (self.kmax - self.kmin) * (self.rmax - self.rmin) / math.pi
        self.max_groups = min(
            len(model.groups),
            max(0, int((self.n_idp - 1 - self.physical.idp_margin) // 3)),
        )
        if self.max_groups < 1:
            raise ValueError(
                "Data do not support even one parameter group under the independent-point budget."
            )
        self.device = torch.device(settings.device)
        self.dtype = torch.float64
        self.paths = [p for g in model.groups for p in g.paths]
        self.indices, cursor = [], 0
        for g in model.groups:
            self.indices.append(list(range(cursor, cursor + len(g.paths))))
            cursor += len(g.paths)
        ikmax = int(1.01 + float(max(group.k)) / KSTEP)
        self.k = KSTEP * np.arange(ikmax)
        self.data_chi = np.interp(self.k, group.k, group.chi)
        self.fm = ForwardModel(
            [p.filepath for p in self.paths],
            self.k,
            device=settings.device,
            dtype=self.dtype,
        )
        ds = feffit_dataset(data=group, pathlist=[], transform=self.transform())
        ds.prepare_fit(Parameters())
        self.epsilon_r = np.asarray(ds.epsilon_r, float).reshape(-1)
        if (
            len(self.epsilon_r) != len(settings.kweights)
            or not np.isfinite(self.epsilon_r).all()
            or (self.epsilon_r <= 0).any()
        ):
            raise ValueError(
                "Noise estimation failed; cannot construct a weighted fit."
            )
        self.rt = [
            RSpaceTransform(
                ikmax,
                self.kmin,
                self.kmax,
                kw,
                settings.dk,
                self.rmin,
                self.rmax,
                device=settings.device,
                dtype=self.dtype,
            )
            for kw in settings.kweights
        ]
        chi = torch.as_tensor(self.data_chi, device=self.device, dtype=self.dtype)
        scale = KSTEP / math.sqrt(math.pi)
        self.scales = [scale / eps for eps in self.epsilon_r]
        self.D = torch.cat([rt.to_R(chi) * s for rt, s in zip(self.rt, self.scales)])
        self.dnorm = float(self.D.square().sum())
        if not math.isfinite(self.dnorm) or self.dnorm <= 1e-20:
            raise ValueError("No finite EXAFS signal in the fitting window.")
        self.cache = {}
        self.evaluations = 0

    def transform(self):
        return feffit_transform(
            kmin=self.kmin,
            kmax=self.kmax,
            kweight=list(self.settings.kweights),
            dk=self.settings.dk,
            window="hanning",
            rmin=self.rmin,
            rmax=self.rmax,
        )

    def feasible(self, subset):
        return (
            1 <= len(subset) <= self.max_groups
            and len(set(subset)) == len(subset)
            and all(0 <= i < len(self.model.groups) for i in subset)
        )

    def bounds(self, subset):
        p = self.physical
        pairs = [p.de0] + [
            pair for _ in subset for pair in (p.amplitude, p.dr, p.sigma2)
        ]
        return np.asarray(pairs, float).T

    def normalize(self, subset, physical):
        lo, hi = self.bounds(subset)
        return np.clip(2 * (np.asarray(physical) - lo) / (hi - lo) - 1, -1, 1)

    def physical_values(self, subset, x):
        lo, hi = self.bounds(subset)
        return lo + (np.clip(np.asarray(x), -1, 1) + 1) * (hi - lo) / 2

    def initial(self, subset):
        return self.normalize(
            subset, [0.0] + [v for _ in subset for v in (1.0, 0.0, 0.006)]
        )

    def model_chi_tensor(self, subset, x):
        columns, values = self.group_chi_tensor(subset, x)
        amplitudes = values[:, 1::3]
        return (columns * amplitudes[..., None]).sum(1)

    def group_chi_tensor(self, subset, x):
        if x.ndim == 1:
            x = x.unsqueeze(0)
        lo, hi = (
            torch.as_tensor(a, dtype=x.dtype, device=x.device)
            for a in self.bounds(subset)
        )
        values = lo + (x.clamp(-1, 1) + 1) * (hi - lo) / 2
        columns = []
        for j, index in enumerate(subset):
            amplitude, dr, ss = values[:, 1 + 3 * j : 4 + 3 * j].unbind(-1)
            theta = torch.stack((dr, ss, values[:, 0]), -1)
            result = torch.zeros(
                (x.shape[0], len(self.k)), device=self.device, dtype=self.dtype
            )
            for pidx in self.indices[index]:
                p = self.paths[pidx]
                result = result + (
                    self.physical.s02
                    * p.degen
                    * p.weight
                    * self.fm.chi_unit(pidx, theta)
                )
            columns.append(result)
        return torch.stack(columns, 1), values

    def variable_projection(self, subset, x):
        """Box-constrained linear amplitudes; same bounds as the final physical fit.

        Envelope gradients optimize nonlinear parameters while amplitudes are
        solved in a tiny positive box QP. This removes the N/sigma2 search valley.
        """
        columns, _ = self.group_chi_tensor(subset, x)
        matrix = torch.cat(
            [rt.to_R(columns) * s for rt, s in zip(self.rt, self.scales)], -1
        ).transpose(1, 2)
        with torch.no_grad():
            gram = matrix.transpose(1, 2) @ matrix
            rhs = (matrix.transpose(1, 2) @ self.D[None, :, None]).squeeze(-1)
            diagonal = gram.diagonal(dim1=-2, dim2=-1).clamp_min(1e-15)
            eye = torch.eye(len(subset), device=x.device, dtype=x.dtype)[None]
            q = torch.linalg.solve(
                gram + eye * diagonal.mean(-1)[:, None, None] * 1e-8, rhs
            )
            lo, hi = self.physical.amplitude
            q = q.clamp(lo, hi)
            for _ in range(16):
                for j in range(len(subset)):
                    q[:, j] = (
                        (
                            rhs[:, j]
                            - (gram[:, j, :] * q).sum(-1)
                            + diagonal[:, j] * q[:, j]
                        )
                        / diagonal[:, j]
                    ).clamp(lo, hi)
        residual = (matrix @ q[..., None]).squeeze(-1) - self.D
        return residual.square().sum(-1) / self.dnorm, q

    def residual_tensor(self, subset, x):
        chi = self.model_chi_tensor(subset, x)
        return (
            torch.cat([rt.to_R(chi) * s for rt, s in zip(self.rt, self.scales)], -1)
            - self.D
        )

    def r_tensor(self, subset, x):
        return self.residual_tensor(subset, x).square().sum(-1) / self.dnorm

    def value(self, subset, x):
        with torch.no_grad():
            v = self.r_tensor(
                subset, torch.as_tensor(x, dtype=self.dtype, device=self.device)
            )
        self.evaluations += 1
        return float(v[0])

    def score(self, r, size):
        # BIC/N_idp up to a constant; comparable only inside THIS fixed problem.
        return (
            math.log(max(float(r), 1e-15))
            + self.physical.n_varys(size) * math.log(self.n_idp) / self.n_idp
        )

    def candidate(self, subset, x, origin="screen"):
        subset = tuple(subset)
        if not self.feasible(subset):
            raise ValueError("Infeasible path group subset.")
        r = self.value(subset, x)
        if not math.isfinite(r):
            raise ValueError("Non-finite objective.")
        return Candidate(
            subset,
            np.clip(np.asarray(x, float), -1, 1),
            r,
            self.score(r, len(subset)),
            origin,
        )

    def screen(self, subset):
        subset = tuple(sorted(subset))
        if not self.feasible(subset):
            raise ValueError("Subset violates physical/Nyquist constraints.")
        if subset in self.cache:
            return self.cache[subset]
        seed = int(
            hashlib.sha256(f"{self.settings.rl.seed}:{subset}".encode()).hexdigest()[
                :8
            ],
            16,
        )
        rng = np.random.default_rng(seed)
        n = self.settings.rl.n_starts
        x0 = self.initial(subset)
        x = rng.uniform(-1, 1, (n, len(x0)))
        x[: max(1, n // 2)] = np.clip(
            x0 + rng.normal(0, 0.25, (max(1, n // 2), len(x0))), -1, 1
        )
        x[0] = x0
        xt = torch.as_tensor(x, device=self.device, dtype=self.dtype)
        with torch.no_grad():
            r, amplitudes = self.variable_projection(subset, xt)
            self.set_amplitudes(xt, amplitudes)
            ids = torch.argsort(r)[: min(3, n)]
        theta = xt[ids].clone().detach().requires_grad_(True)
        best_x, best_r = theta.detach().clone(), r[ids].clone()
        optimizer = torch.optim.Adam([theta], lr=0.045)
        for _ in range(self.settings.rl.polish_steps):
            optimizer.zero_grad()
            loss = self.variable_projection(subset, theta)[0].sum()
            loss.backward()
            optimizer.step()
            with torch.no_grad():
                theta.clamp_(-1, 1)
                rr, amplitudes = self.variable_projection(subset, theta)
                self.set_amplitudes(theta, amplitudes)
                better = rr < best_r
                best_x[better], best_r[better] = theta[better], rr[better]
        j = int(torch.argmin(best_r))
        result = self.candidate(subset, best_x[j].cpu().numpy())
        self.cache[subset] = result
        return result

    def set_amplitudes(self, x, amplitudes):
        lo, hi = self.physical.amplitude
        x[:, 1::3] = 2 * (amplitudes - lo) / (hi - lo) - 1

    def fit_larch(self, candidate):
        """Use EXACT same constraints, path grouping and noise-weighted residual."""
        subset = candidate.subset
        if not self.feasible(subset):
            raise ValueError("Final fit violates parameter budget.")
        # lmfit's bound transform has zero derivative at the exact bound.
        # Start just inside, preserving the hard bounds throughout fitting.
        values = self.physical_values(subset, np.clip(candidate.x, -0.995, 0.995))
        p = self.physical
        pars = dict(de0=param(values[0], vary=True, min=p.de0[0], max=p.de0[1]))
        pathlist = []
        for j, i in enumerate(subset):
            for key, value, bound in zip(
                (f"a{j}", f"dr{j}", f"ss{j}"),
                values[1 + 3 * j : 4 + 3 * j],
                (p.amplitude, p.dr, p.sigma2),
            ):
                pars[key] = param(float(value), vary=True, min=bound[0], max=bound[1])
            for path in self.model.groups[i].paths:
                pathlist.append(
                    feffpath(
                        path.filepath,
                        label=path.id,
                        degen=1.0,
                        s02=f"{p.s02*path.degen*path.weight:.16g}*a{j}",
                        e0="de0",
                        deltar=f"dr{j}",
                        sigma2=f"ss{j}",
                    )
                )
        ds = feffit_dataset(
            data=self.group, pathlist=pathlist, transform=self.transform()
        )
        out = feffit(param_group(**pars), ds, max_nfev=self.settings.max_nfev)
        physical = [out.params["de0"].value]
        for j in range(len(subset)):
            physical.extend(out.params[k].value for k in (f"a{j}", f"dr{j}", f"ss{j}"))
        result = self.candidate(subset, self.normalize(subset, physical), "larch")
        mismatch = abs(result.r - float(out.rfactor))
        if mismatch > 1e-6:
            raise RuntimeError(
                f"Forward-model/FEFFIT objective mismatch: {mismatch:.3g}"
            )
        if int(out.nvarys) != p.n_varys(len(subset)):
            raise RuntimeError("Independent parameter count disagrees with FEFFIT.")
        return result, out, feffit_report(out)
