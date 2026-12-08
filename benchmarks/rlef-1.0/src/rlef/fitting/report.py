"""Machine-readable provenance, full uncertainty reports and consistently scaled plots."""

from pathlib import Path
import csv
import json
import math
import html
import numpy as np
import torch
from .parameterization import CALIBRATION_PARAMETERIZATION, calibration_parameterization_sha256


def clean(value):
    if isinstance(value, dict):
        return {str(k): clean(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [clean(v) for v in value]
    if isinstance(value, np.ndarray):
        return clean(value.tolist())
    if isinstance(value, np.generic):
        return clean(value.item())
    if isinstance(value, float) and not math.isfinite(value):
        return None
    if isinstance(value, Path):
        return str(value)
    return value


def write_json(path, data):
    Path(path).write_text(
        json.dumps(clean(data), ensure_ascii=False, indent=2, allow_nan=False),
        encoding="utf-8",
    )


def table(path, rows):
    if rows:
        with Path(path).open("w", newline="", encoding="utf-8-sig") as stream:
            writer = csv.DictWriter(stream, fieldnames=list(rows[0]))
            writer.writeheader()
            writer.writerows(rows)


def save_preprocess(pp, data, outdir, rmin=1.0, plots=None):
    from ..plotting import plot_preprocessing

    plot_preprocessing(pp, outdir, rmin, plots)
    g = pp["group"]
    write_json(
        outdir / "preprocessing.json", {k: v for k, v in pp.items() if k != "group"}
    )
    np.savez_compressed(
        outdir / "preprocessed.npz",
        energy=g.energy,
        mu=g.mu,
        norm=g.norm,
        flat=g.flat,
        pre_edge=g.pre_edge,
        post_edge=g.post_edge,
        k=g.k,
        chi=g.chi,
        r=g.r,
        chir=g.chir,
        display_k=g.display_k,
        display_chi=g.display_chi,
    )
    np.savetxt(
        outdir / "normalization.csv",
        np.column_stack((g.energy, g.mu, g.pre_edge, g.post_edge, g.norm, g.flat)),
        delimiter=",",
        header="energy_eV,mu,pre_edge,post_edge,norm,flat",
        comments="",
    )


def save_report(problem, fit, pp, manifest, outdir, plots=None):

    outdir = Path(outdir)
    candidate, out = fit["candidate"], fit["out"]
    s02 = out.params["s02"]
    with torch.no_grad():
        chi = (
            problem.model_chi_tensor(
                candidate.subset,
                torch.as_tensor(
                    candidate.x, dtype=problem.dtype, device=problem.device
                ),
            )[0]
            .cpu()
            .numpy()
        )
    rows, path_rows = [], []
    bindings = problem.path_parameter_names(candidate.subset)
    for i, names in zip(candidate.subset, bindings):
        group = problem.model.groups[i]
        a, dr, ss, de0 = [out.params[names[key]] for key in ("a", "dr", "sigma2", "de0")]
        rows.append(
            dict(
                group=group.id,
                type=group.kind,
                scatterers="-".join(group.atoms),
                paths=len(group.paths),
                reff_A=group.reff,
                amplitude_scale=a.value,
                amplitude_err=a.stderr,
                N_average=group.degeneracy * a.value if group.kind == "SS" else None,
                N_average_err=(
                    group.degeneracy * a.stderr
                    if group.kind == "SS" and a.stderr is not None
                    else None
                ),
                R_average_A=group.reff + dr.value,
                dR_A=dr.value,
                dR_err=dr.stderr,
                sigma2_A2=ss.value,
                sigma2_err=ss.stderr,
                de0_eV=de0.value,
                de0_err=de0.stderr,
                S02=s02.value,
                S02_fixed=not s02.vary,
                N_fixed=not a.vary,
            )
        )
        for p in group.paths:
            path_rows.append(
                dict(
                    path=p.id,
                    template_cif=p.template_cif,
                    group=group.id,
                    type=p.kind,
                    scatterers="-".join(group.atoms),
                    site=p.site,
                    site_fraction=p.weight,
                    degen=p.degen,
                    amplitude_scale=a.value,
                    amplitude_err=a.stderr,
                    N_local=p.degen * a.value if p.kind == "SS" else None,
                    N_local_err=(
                        p.degen * a.stderr
                        if p.kind == "SS" and a.stderr is not None
                        else None
                    ),
                    N_fixed=not a.vary,
                    S02=s02.value,
                    S02_fixed=not s02.vary,
                    effective_amplitude=s02.value * p.degen * p.weight * a.value,
                    Reff_A=p.reff,
                    R_eff_A=p.reff + dr.value,
                    dR_A=dr.value,
                    dR_err=dr.stderr,
                    sigma2_A2=ss.value,
                    sigma2_err=ss.stderr,
                    de0_eV=de0.value,
                    de0_err=de0.stderr,
                    amplitude_parameter=names["a"],
                    dR_parameter=names["dr"],
                    sigma2_parameter=names["sigma2"],
                    de0_parameter=names["de0"],
                    de0_binding_scope=("scattering_element" if problem.physical.calibrate_s02 else "path"),
                )
            )
    parameters = {
        name: dict(
            value=out.params[name].value,
            stderr=out.params[name].stderr,
            min=out.params[name].min,
            max=out.params[name].max,
            correlations=out.params[name].correl,
        )
        for name in out.var_names
    }
    result = dict(
        schema_version=4,
        S02=s02.value,
        S02_stderr=s02.stderr if s02.vary else None,
        S02_vary=bool(s02.vary),
        uncertainty_scope="Other-sample parameter errors are conditional on fixed calibrated S02; calibration error recorded separately.",
        numerical_attempts=getattr(out, "numerical_attempts", []),
        quality=fit["quality"],
        R_factor=candidate.r,
        R_larch=float(out.rfactor),
        chi2_reduced=float(out.chi2_reduced),
        bic=float(out.bic),
        comparison_score=candidate.score,
        n_varys=int(out.nvarys),
        n_independent=problem.n_idp,
        fit_window=dict(
            kmin=problem.kmin,
            kmax=problem.kmax,
            rmin=problem.rmin,
            rmax=problem.rmax,
            kweights=problem.settings.kweights,
        ),
        parameters=parameters,
        covariance=out.covar,
        groups=rows,
        paths=path_rows,
        selected_group_ids=[problem.model.groups[i].id for i in candidate.subset],
        selected_pool_indices=candidate.subset,
        theta_normalized=candidate.x,
        alternatives=fit["alternatives"],
        rl=dict(path_selection=fit["meta"], parameter_refinement=fit["refine"]),
        errors=fit["errors"],
        wall_time=fit["wall_time"],
        manifest=manifest,
    )
    if problem.physical.calibrate_s02:
        result.update(
            calibration_scope="first_shell",
            calibration_parameterization=CALIBRATION_PARAMETERIZATION,
            calibration_parameterization_sha256=calibration_parameterization_sha256(),
        )
    table(outdir / "fit_report.csv", rows)
    table(outdir / "path_parameters.csv", path_rows)
    write_json(outdir / "result.json", result)
    (outdir / "feffit_report.txt").write_text(fit["text"], encoding="utf-8")
    arrays = dict(k=problem.k, data_chi=problem.data_chi, model_chi=chi)
    from ..plotting import full_transform, plot_result

    arrays["k_observed"] = np.asarray(problem.group.display_k)
    arrays["chi_observed"] = np.asarray(problem.group.display_chi)
    arrays["model_observed"] = problem.predict_chi(
        candidate.subset, candidate.x, arrays["k_observed"]
    )
    per_weight = {}
    dc = torch.as_tensor(problem.data_chi, device=problem.device, dtype=problem.dtype)
    mc = torch.as_tensor(chi, device=problem.device, dtype=problem.dtype)
    for rt, kw in zip(problem.rt, problem.settings.kweights):
        d = rt.to_R(dc).cpu().numpy() * K_SCALE
        m = rt.to_R(mc).cpu().numpy() * K_SCALE
        per_weight[str(kw)] = float(np.sum((d - m) ** 2) / np.sum(d**2))
        arrays[f"r_kw{kw}"] = rt.r
        arrays[f"data_R_kw{kw}"] = d
        arrays[f"model_R_kw{kw}"] = m
        r, dfull = full_transform(
            problem.k, problem.data_chi, result["fit_window"], kw, problem.settings.dk
        )
        _, mfull = full_transform(
            problem.k, chi, result["fit_window"], kw, problem.settings.dk
        )
        sl = slice(rt.irmin, rt.irmax)
        np.testing.assert_allclose(
            dfull[sl], d[: rt.nr] + 1j * d[rt.nr :], rtol=1e-10, atol=1e-10
        )
        np.testing.assert_allclose(
            mfull[sl], m[: rt.nr] + 1j * m[rt.nr :], rtol=1e-10, atol=1e-10
        )
        arrays[f"r_full_kw{kw}"] = r
        arrays[f"data_R_full_kw{kw}"] = dfull
        arrays[f"model_R_full_kw{kw}"] = mfull
        np.savetxt(
            outdir / f"curves_R_kw{kw}.csv",
            np.column_stack(
                (
                    r,
                    dfull.real,
                    dfull.imag,
                    np.abs(dfull),
                    mfull.real,
                    mfull.imag,
                    np.abs(mfull),
                )
            ),
            delimiter=",",
            header="R_A,data_real,data_imag,data_magnitude,model_real,model_imag,model_magnitude",
            comments="",
        )
    np.savetxt(
        outdir / "curves_k.csv",
        np.column_stack(
            (arrays["k_observed"], arrays["chi_observed"], arrays["model_observed"])
        ),
        delimiter=",",
        header="k_inverse_A,data_chi,model_chi",
        comments="",
    )
    np.savez_compressed(outdir / "fit_curves.npz", **arrays)
    result["R_by_kweight"] = per_weight
    write_json(outdir / "result.json", result)
    plot_result(outdir, options=plots)
    notes = (
        fit["quality"]["failures"]
        + fit["quality"]["review"]
        + fit["quality"]["unknown"]
    )
    parameterization_text = (
        "First-shell calibration uses one global S02 and fixed CIF coordination/site weights. "
        "DeltaE0 is shared by scattering element across absorber sites; deltaR and sigma2 are independent per path."
        if problem.physical.calibrate_s02 else
        "DeltaE0, deltaR, sigma2 and amplitude are independent for each fitted path."
    )
    summary = f"""<!doctype html><meta charset="utf-8"><title>EXAFS fit</title>
<style>body{{font:16px system-ui;max-width:1200px;margin:40px auto;color:#233}}img{{max-width:100%}}td,th{{padding:8px;border-bottom:1px solid #ddd}}code{{background:#eee}}</style>
<h1>{html.escape(manifest['sample'])}: {fit['quality']['status']}</h1>
<p>S₀² = {s02.value:.8f} ({'calibrated; CIF coordination fixed' if s02.vary else 'fixed from calibration or explicit configuration'}). {parameterization_text}</p>
<p>Joint R-factor: {candidate.r:.5g}; independent points: {problem.n_idp:.2f}; parameters: {out.nvarys}.</p>
<p>R-factor describes the fitted R window. Full k-space and 0–6 Å R-space curves are displayed. Shading marks the actual fit window. R is not phase corrected.</p>
<p>{html.escape('; '.join(notes) or 'Configured numerical and parameter checks passed.')}</p>
<p>{html.escape(problem.physical.s02_source)}. Results are conditional on the supplied structural model.</p>
<p><a href="fitting.pdf">Vector k/R PDF</a> | <a href="fitting.svg">Editable SVG</a> | <a href="fitting_all_weights.png">All k weights</a> | <a href="curves_k.csv">k curves CSV</a></p>
<p>Normalization uses both pre-edge and post-edge fits. Panel (b) shows the flattened spectrum. <a href="normalization.csv">Pre/post-edge curves, norm and flat (CSV)</a></p>
<img src="preprocessing.png"><img src="fitting.png"><img src="fitting_R.png">
<p><a href="result.json">Full result and RL traces</a> | <a href="fit_report.csv">Parameter groups</a> | <a href="path_parameters.csv">Individual paths</a> | <a href="feffit_report.txt">FEFFIT report</a></p>"""
    (outdir / "report.html").write_text(summary, encoding="utf-8")
    return result


K_SCALE = 0.05 / math.sqrt(math.pi)
