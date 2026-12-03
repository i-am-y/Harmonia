"""Structural/numeric validation before domain-dependent quality thresholds."""
import math

GATE_VERSION = "2.2-explicit-CN-denominator-contract"
CORRELATION_THRESHOLD = 0.95


def finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def cn_unavailable(fit):
    """Null CN is valid only under the explicit new uncalibrated v4 contract."""
    cfg=fit.get('scientific_model') or {}
    return (fit.get('schema_version')=='xafs-fit-v4' and
        fit.get('s02_method')=='uncalibrated_effective_amplitude' and
        all(fit.get(k) is None for k in ('s02_fixed','s02_assumed')) and
        all(cfg.get(k) is None for k in ('fit_s02','calibration_record','conditional_calibration_record')))


def _basic_failures(fit):
    failures = []
    bad = nonfinite_paths(fit)
    if bad:
        failures.append("Non-finite values in result: " + ", ".join(bad[:8]))
    if fit.get("fit_ok") is not True:
        failures.append("optimizer success is missing or false")
    for name in ("amplitude_S02", "delta_E0_eV"):
        if not finite(fit.get(name)):
            failures.append(f"{name} is missing or non-finite")
    for name in ("k_window", "r_window"):
        win = fit.get(name)
        if (not isinstance(win, (list, tuple)) or len(win) != 2
                or not all(finite(v) for v in win) or not 0 <= win[0] < win[1]):
            failures.append(f"{name} must contain two finite increasing nonnegative bounds")
    stats = fit.get("fit_statistics")
    if not isinstance(stats, dict):
        failures.append("fit_statistics is missing or invalid")
    else:
        rf, nv = stats.get("r_factor"), stats.get("n_variables")
        if not finite(rf) or rf < 0:
            failures.append("r_factor must be finite and nonnegative")
        if not finite(nv) or nv <= 0 or int(nv) != nv:
            failures.append("n_variables must be a positive integer")
    shells = fit.get("shells")
    if not isinstance(shells, list) or not shells:
        failures.append("shells must be a nonempty list")
        return failures
    for i, shell in enumerate(shells):
        if not isinstance(shell, dict):
            failures.append(f"shell {i} is not an object")
            continue
        names = ["R_eff_crystal", "bond_length_fit", "delta_R", "sigma2", "crystal_degeneracy"]
        if shell.get("scattering_type", "single") == "single" and not (
                cn_unavailable(fit) and shell.get('cn_provenance')=='uncalibrated_amplitude' and
                'coordination_number' in shell and shell['coordination_number'] is None):
            names.append("coordination_number")
        for name in names:
            if not finite(shell.get(name)):
                failures.append(f"shell {i}: {name} is missing or non-finite")
        for name in ("R_eff_crystal", "bond_length_fit", "crystal_degeneracy"):
            if finite(shell.get(name)) and shell[name] <= 0:
                failures.append(f"shell {i}: {name} must be positive")
    return failures


def input_issues(fit):
    """Full structured reasons; prompt summaries must not erase this evidence."""
    basic = _basic_failures(fit)
    if basic:
        return [dict(code='required_numeric_field_invalid', path='$', message=s,
                     stage='input_integrity') for s in basic]
    from .result_contract import numeric_issues
    return numeric_issues(fit)


def input_failures(fit):
    return [issue['message'] for issue in input_issues(fit)]


def identifiability_warnings(fit):
    if fit.get('schema_version') == 'xafs-fit-v4':
        from .covariance import validate_covariance
        params = fit.get('params') or {}
        errors = fit.get('parameter_errors') or {}
        checked = validate_covariance(fit.get('parameter_covariance'), errors, list(params))
        warnings = []
        if checked['status'] != 'available':
            warnings.append('Parameter covariance is '+checked['status']+'; uncertainty estimates are unverified: '+', '.join(checked['reasons']))
        missing = [n for n in params if errors.get(n) is None]
        if missing: warnings.append('Standard errors unavailable for: '+', '.join(missing))
        return warnings
    diagnostics = fit.get("parameter_diagnostics")
    if not isinstance(diagnostics, dict):
        return ["Parameter covariance/standard-error diagnostics unavailable; identifiability is unverified."]
    warnings = []
    if not diagnostics.get("covariance_finite"):
        warnings.append("Parameter covariance is unavailable or non-finite; uncertainty estimates are unverified.")
    if diagnostics.get("missing_errors"):
        warnings.append("Standard errors unavailable for: " + ", ".join(diagnostics["missing_errors"]))
    if diagnostics.get("strong_correlations"):
        warnings.append(f"Strong parameter correlations (|rho| >= {CORRELATION_THRESHOLD}); individual parameters may not be identifiable.")
    return warnings


def nonfinite_paths(value, prefix=""):
    paths = []
    if isinstance(value, float) and not math.isfinite(value):
        paths.append(prefix or '$')
    elif isinstance(value, dict):
        for key, child in value.items():
            paths.extend(nonfinite_paths(child, f"{prefix}.{key}" if prefix else str(key)))
    elif isinstance(value, (list, tuple)):
        for i, child in enumerate(value):
            paths.extend(nonfinite_paths(child, f"{prefix}.{i}"))
    return paths
