"""Fit assessment. Unknown uncertainty never silently passes."""

import math


def finite(value):
    try:
        return value is not None and math.isfinite(float(value))
    except (TypeError, ValueError):
        return False


def check_shell(shell, n_ratio=1.0, ss_ratio=None):
    reasons = []
    n, error = shell.get("N"), shell.get("N_err")
    if not finite(n) or n <= 0:
        reasons.append("N is missing, non-finite or non-positive")
    if not shell.get("N_fixed", False):
        if not finite(error) or error < 0:
            reasons.append("N uncertainty unavailable")
        elif finite(n) and error > n_ratio * n:
            reasons.append("N relative uncertainty exceeds threshold")
    if ss_ratio is not None:
        s, e = shell.get("sigma2"), shell.get("sigma2_err")
        if not finite(s) or s <= 0 or not finite(e) or e < 0:
            reasons.append("sigma2 or its uncertainty unavailable")
        elif e > ss_ratio * s:
            reasons.append("sigma2 relative uncertainty exceeds threshold")
    return not reasons, reasons


def assess(problem, candidate, out):
    failures, review, unknown = [], [], []
    if "s02" in out.params and not 0.6 <= out.params["s02"].value < 1.0:
        failures.append("S02 must satisfy 0.6 <= S02 < 1.0")
    if not out.success:
        failures.append(f"Optimizer did not converge: {out.message}")
    if (
        not problem.feasible(candidate.subset)
        or out.nvarys > problem.n_idp - problem.physical.idp_margin
    ):
        failures.append("Independent-point budget violated")
    if not finite(candidate.r) or not finite(out.chi2_reduced):
        failures.append("Non-finite fit statistics")
    elif candidate.r > problem.settings.acceptable_r:
        review.append(
            f"R-factor {candidate.r:.4g} exceeds {problem.settings.acceptable_r}; inspect unmodelled signal"
        )
    if finite(out.chi2_reduced) and out.chi2_reduced > 10:
        review.append(
            "Reduced chi-square exceeds 10: noise or model inadequacy needs assessment; threshold is a diagnostic heuristic"
        )
    boundary, correlations = [], []
    for name in out.var_names:
        par = out.params[name]
        if not finite(par.value):
            failures.append(f"{name}: non-finite value")
        elif not par.min - 1e-10 <= par.value <= par.max + 1e-10:
            failures.append(f"{name}: physical bounds violated")
        if not finite(par.stderr):
            unknown.append(f"{name}: uncertainty unavailable")
        elif name.startswith(
            ("a", "ss")
        ) and par.stderr > problem.settings.max_relative_error * abs(par.value):
            review.append(f"{name}: large relative uncertainty")
        width = par.max - par.min
        if (
            finite(width)
            and width > 0
            and min(par.value - par.min, par.max - par.value) / width < 0.002
        ):
            boundary.append(name)
        for other, value in (par.correl or {}).items():
            if name < other and abs(value) > 0.98:
                correlations.append(
                    dict(first=name, second=other, correlation=float(value))
                )
    if boundary:
        review.append("Parameters near bounds: " + ", ".join(boundary))
    if correlations:
        review.append("Parameter correlations exceed 0.98")
    if not out.errorbars or out.covar is None:
        unknown.append("Covariance/error estimate unavailable")
    status = (
        "failed"
        if failures
        else "indeterminate" if unknown else "review" if review else "accepted"
    )
    return dict(
        status=status,
        recommended=status == "accepted",
        failures=failures,
        review=review,
        unknown=unknown,
        boundary=boundary,
        correlations=correlations,
        interpretation=(
            "First-shell calibration: dE0 shared by scattering element across sites; "
            "independent path dR and sigma2; fixed CIF coordination/site weights. "
            "Conditional on CIF and bounds, not proof of unique structure."
            if problem.physical.calibrate_s02 else
            "Per-path dE0, dR and sigma2; conditional on CIF, bounds and S02 calibration. "
            "Not a proof of unique structure."
        ),
    )
