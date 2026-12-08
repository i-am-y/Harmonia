"""Final FEFF model with an explicit per-path parameter binding map.

Normal fit: [a, dR, sigma2, dE0] for each path; fixed calibrated S02.
Standard calibration: one S02; independent path dR/sigma2; dE0 by scattering
chemical element across absorber sites; fixed a=1 with original CIF weights.
The four-parameter background diagnostic is separate from these final models.
"""

import math
import numpy as np
import torch
from larch.xafs import feffit_dataset, feffpath, feffit, feffit_report
from larch.fitting import param, param_group
from ..preprocess.diagnostic import DiagnosticFitProblem, Candidate


class FitProblem(DiagnosticFitProblem):
    def __init__(self, group, model, settings, kmin, kmax, rmax, rmin=None):
        if settings.physics.diagnostic:
            raise ValueError("Use DiagnosticFitProblem for background diagnostics.")
        if any(len(g.paths) != 1 for g in model.groups):
            raise ValueError(
                "Final model must contain one FEFF path per parameter block."
            )
        super().__init__(group, model, settings, kmin, kmax, rmax, rmin)
        self.required_subset = (
            tuple(range(len(model.groups))) if self.physical.calibrate_s02 else None
        )
        if self.required_subset is not None:
            if any(group.kind != "SS" or len(group.atoms) != 1 for group in model.groups):
                raise ValueError("S02 calibration only supports first-shell SS paths.")
            self.max_groups = len(model.groups)
            required_count = self.n_varys(self.required_subset)
            available = self.n_idp - self.physical.idp_margin
            if required_count > available:
                raise ValueError(
                    "The complete first-shell calibration exceeds the independent-point "
                    f"budget: {required_count} free parameters are required, but "
                    f"N_ind - margin = {self.n_idp:.6g} - {self.physical.idp_margin:.6g} "
                    f"= {available:.6g}; its fixed CIF contributions cannot be removed."
                )
        else:
            self.max_groups = min(
                len(model.groups),
                max(0, int((self.n_idp - self.physical.idp_margin) // 4)),
            )
            if self.max_groups < 1:
                raise ValueError("Insufficient independent points for one per-path model.")

    def feasible(self, subset):
        if not super().feasible(subset):
            return False
        required = getattr(self, "required_subset", None)
        return required is None or set(subset) == set(required)

    def path_parameter_names(self, subset):
        """Names used by each path; repeated calibration E0 names are intentional."""
        return [
            dict(
                a=f"a{j}",
                dr=f"dr{j}",
                sigma2=f"ss{j}",
                de0=(
                    f"de0_{self.model.groups[index].atoms[0]}"
                    if self.physical.calibrate_s02
                    else f"de0_{j}"
                ),
            )
            for j, index in enumerate(subset)
        ]

    def parameter_names(self, subset):
        names = ["s02"] if self.physical.calibrate_s02 else []
        for mapping in self.path_parameter_names(subset):
            if not self.physical.calibrate_s02:
                names.append(mapping["a"])
            names.extend((mapping["dr"], mapping["sigma2"], mapping["de0"]))
        return list(dict.fromkeys(names))

    def n_varys(self, subset):
        return len(self.parameter_names(subset))

    def score(self, r, size):
        if isinstance(size, (int, np.integer)):
            if self.physical.calibrate_s02:
                required = self.required_subset
                if size != len(required):
                    raise ValueError("Calibration score requires the complete first shell.")
                count = self.n_varys(required)
            else:
                count = self.physical.n_varys(size)
        else:
            count = self.n_varys(size)
        return math.log(max(float(r), 1e-15)) + count * math.log(self.n_idp) / self.n_idp

    def parameter_bounds(self, subset):
        """Unique parameter bounds keyed by the same names as the fitting vector."""
        p = self.physical
        bounds = {"s02": p.s02_bounds} if p.calibrate_s02 else {}
        for mapping in self.path_parameter_names(subset):
            if not p.calibrate_s02:
                bounds[mapping["a"]] = p.amplitude
            bounds[mapping["dr"]] = p.dr
            bounds[mapping["sigma2"]] = p.sigma2
            bounds[mapping["de0"]] = p.de0
        return bounds

    def bounds(self, subset):
        pairs = self.parameter_bounds(subset)
        return np.asarray([pairs[name] for name in self.parameter_names(subset)], float).T

    def initial(self, subset):
        values = {}
        if self.physical.calibrate_s02:
            values["s02"] = self.physical.s02
        for mapping in self.path_parameter_names(subset):
            values.update({mapping["a"]: 1.0, mapping["dr"]: 0.0,
                           mapping["sigma2"]: 0.006, mapping["de0"]: 0.0})
        return self.normalize(subset, [values[name] for name in self.parameter_names(subset)])

    def amplitude_bounds(self):
        return (
            self.physical.s02_bounds
            if self.physical.calibrate_s02
            else self.physical.amplitude
        )

    def set_amplitudes(self, x, amplitudes):
        lo, hi = self.amplitude_bounds()
        if self.physical.calibrate_s02:
            x[:, :1] = 2 * (amplitudes - lo) / (hi - lo) - 1
        else:
            x[:, ::4] = 2 * (amplitudes - lo) / (hi - lo) - 1

    def group_chi_tensor(self, subset, x, *, forward_model=None):
        forward_model = self.fm if forward_model is None else forward_model
        if x.ndim == 1:
            x = x.unsqueeze(0)
        lo, hi = (
            torch.as_tensor(a, dtype=x.dtype, device=x.device)
            for a in self.bounds(subset)
        )
        values = lo + (x.clamp(-1, 1) + 1) * (hi - lo) / 2
        parameter_indices = {name: i for i, name in enumerate(self.parameter_names(subset))}
        columns = []
        for index, mapping in zip(subset, self.path_parameter_names(subset)):
            dr, ss, de0 = (values[:, parameter_indices[mapping[family]]]
                           for family in ("dr", "sigma2", "de0"))
            theta = torch.stack((dr, ss, de0), -1)
            pidx = self.indices[index][0]
            path = self.paths[pidx]
            factor = path.degen * path.weight
            if not self.physical.calibrate_s02:
                factor *= self.physical.s02
            columns.append(factor * forward_model.chi_unit(pidx, theta))
        return torch.stack(columns, 1), values

    def model_chi_tensor(self, subset, x, *, forward_model=None):
        columns, values = self.group_chi_tensor(subset, x, forward_model=forward_model)
        if self.physical.calibrate_s02:
            return columns.sum(1) * values[:, :1]
        return (columns * values[:, ::4, None]).sum(1)

    def predict_chi(self, subset, x, k):
        """Evaluate fitted parameters on a display grid without changing the fit."""
        from .._engine.forward_model import ForwardModel

        fm = ForwardModel(
            [p.filepath for p in self.paths],
            np.asarray(k),
            device=self.device,
            dtype=self.dtype,
        )
        with torch.no_grad():
            return (
                self.model_chi_tensor(
                    subset,
                    torch.as_tensor(x, device=self.device, dtype=self.dtype),
                    forward_model=fm,
                )[0]
                .cpu()
                .numpy()
            )

    def variable_projection(self, subset, x):
        columns, _ = self.group_chi_tensor(subset, x)
        if self.physical.calibrate_s02:
            columns = columns.sum(1, keepdim=True)
        matrix = torch.cat(
            [rt.to_R(columns) * s for rt, s in zip(self.rt, self.scales)], -1
        ).transpose(1, 2)
        with torch.no_grad():
            gram = matrix.transpose(1, 2) @ matrix
            rhs = (matrix.transpose(1, 2) @ self.D[None, :, None]).squeeze(-1)
            diagonal = gram.diagonal(dim1=-2, dim2=-1).clamp_min(1e-15)
            eye = torch.eye(columns.shape[1], device=x.device, dtype=x.dtype)[None]
            q = torch.linalg.solve(
                gram + eye * diagonal.mean(-1)[:, None, None] * 1e-8, rhs
            )
            lo, hi = self.amplitude_bounds()
            q = q.clamp(lo, hi)
            for _ in range(16):
                for j in range(columns.shape[1]):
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

    def larch_inputs(self, subset, values):
        p = self.physical
        names = self.parameter_names(subset)
        lo, hi = self.bounds(subset)
        pars = {
            name: param(float(value), vary=True, min=float(low), max=float(high))
            for name, value, low, high in zip(names, values, lo, hi)
        }
        if not p.calibrate_s02:
            pars["s02"] = param(p.s02, vary=False)
        paths = []
        for index, mapping in zip(subset, self.path_parameter_names(subset)):
            path = self.model.groups[index].paths[0]
            if p.calibrate_s02:
                pars[mapping["a"]] = param(1.0, vary=False)
            paths.append(
                feffpath(
                    path.filepath,
                    label=path.id,
                    degen=1.0,
                    s02=f"s02*{path.degen*path.weight:.16g}*{mapping['a']}",
                    e0=mapping["de0"],
                    deltar=mapping["dr"],
                    sigma2=mapping["sigma2"],
                )
            )
        dataset = feffit_dataset(
            data=self.group, pathlist=paths, transform=self.transform()
        )
        return param_group(**pars), dataset

    def fit_larch(self, candidate):
        subset = candidate.subset
        if not self.feasible(subset):
            raise ValueError("Final fit violates independent-point budget.")
        values = self.physical_values(subset, np.clip(candidate.x, -0.995, 0.995))
        attempts, successful_outputs = [], []
        for eps, tol in ((1e-8, 1e-6), (1e-6, 1e-5)):
            pars, dataset = self.larch_inputs(subset, values)
            out = feffit(
                pars, dataset, max_nfev=self.settings.max_nfev, epsfcn=eps, tol=tol
            )
            fitted = [out.params[name].value for name in self.parameter_names(subset)]
            result = self.candidate(subset, self.normalize(subset, fitted), "larch")
            if abs(result.r - float(out.rfactor)) > 1e-6:
                raise RuntimeError("Forward-model/FEFFIT objective mismatch.")
            if int(out.nvarys) != self.n_varys(subset):
                raise RuntimeError(
                    "Independent free parameter count disagrees with FEFFIT."
                )
            attempts.append(
                dict(
                    success=bool(out.success),
                    errorbars=bool(out.errorbars),
                    R=result.r,
                    epsfcn=eps,
                    tol=tol,
                    message=out.message,
                )
            )
            successful_outputs.append((result, out))
            if out.success:
                break
            values = self.physical_values(subset, np.clip(result.x, -0.99, 0.99))
        result, out = min(
            successful_outputs, key=lambda item: (not item[1].success, item[0].r)
        )
        out.numerical_attempts = attempts
        return result, out, feffit_report(out)
