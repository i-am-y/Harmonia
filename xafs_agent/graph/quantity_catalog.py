"""Path-specific downstream quantities, their units and reporting scope.

This is a reporting contract, not a replacement for the scientific gates.
Unsupported/proxy outputs remain available as explicitly limited diagnostics.
"""
from __future__ import annotations

import math
import re

VERSION = "xafs-downstream-quantities-v1"


def _finite(value):
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


def _rules(path):
    """Return (unit, scientific quantity, role, error sibling) for a full path."""
    shell = re.fullmatch(r"(shells|multiple_scattering_paths)\.\d+\.(.+)", path)
    if shell:
        name = shell[2]
        rules = {
            "bond_length_fit": ("angstrom", "bond_length", "conditional_fit", "bond_length_err"),
            "bond_length_err": ("angstrom", "bond_length", "standard_error", None),
            "effective_path_length_fit": ("angstrom", None, "effective_ms_length", "effective_path_length_err"),
            "effective_path_length_err": ("angstrom", None, "standard_error", None),
            "delta_R": ("angstrom", "bond_length", "conditional_fit", "delta_R_err"),
            "delta_R_err": ("angstrom", "bond_length", "standard_error", None),
            "sigma2": ("angstrom^2", "sigma2", "conditional_fit", "sigma2_err"),
            "sigma2_err": ("angstrom^2", "sigma2", "standard_error", None),
            "coordination_number": ("dimensionless", "coordination_number", "amplitude_proxy", None),
            "coordination_number_err": ("dimensionless", "coordination_number", "standard_error", None),
            "coordination_number_err_conditional": ("dimensionless", "coordination_number", "standard_error", None),
            "coordination_number_err_calibration": ("dimensionless", "coordination_number", "standard_error", None),
            "R_eff_crystal": ("angstrom", None, "reference_structure", None),
            "crystal_degeneracy": ("dimensionless", None, "reference_structure", None),
            "unweighted_path_degeneracy": ("dimensionless", None, "reference_structure", None),
            "site_weight": ("dimensionless", None, "reference_structure", None),
            "path_scale": ("dimensionless", None, "diagnostic", None),
        }
        return rules.get(name)
    group = re.fullmatch(r"quantity_summary\.groups\.\d+\.(.+)", path)
    if group:
        name = group[1]
        if name in {"distance.single_value", "distance.cif_weighted_mean"}:
            return "angstrom", "bond_length", "conditional_fit", "conditional_standard_error"
        if name == "distance.conditional_standard_error":
            return "angstrom", "bond_length", "standard_error", None
        if re.fullmatch(r"components\.\d+\.value", name):
            return "angstrom", "bond_length", "conditional_fit", "conditional_standard_error"
        if re.fullmatch(r"components\.\d+\.conditional_standard_error", name):
            return "angstrom", "bond_length", "standard_error", None
        if re.fullmatch(r"components\.\d+\.cif_distance", name):
            return "angstrom", None, "reference_structure", None
        if re.fullmatch(r"components\.\d+\.cif_weight", name):
            return "dimensionless", None, "reference_structure", None
        if name == "cn.value":
            return "dimensionless", "coordination_number", "calibrated_amplitude_ratio", "standard_error"
        if name == "cn.proxy_value":
            return "dimensionless", "coordination_number", "amplitude_proxy", None
        if name in {"cn.standard_error", "cn.fit_standard_error", "cn.calibration_standard_error"}:
            return "dimensionless", "coordination_number", "standard_error", None
    if re.fullmatch(r"(fit_statistics|parameter_budget)\.(r_factor|reduced_chi_square|chi_square|n_independent|n_independent_nyquist|n_variables|nind_per_variable)", path):
        return "dimensionless", None, "fit_diagnostic", None
    if re.fullmatch(r"validation\.diagnostics\.(resolution_limit_angstrom)", path):
        return "angstrom", None, "fit_diagnostic", None
    if re.fullmatch(r"(params|parameter_errors)\.(.+)", path):
        name = path.split(".")[-1]
        role = "standard_error" if path.startswith("parameter_errors.") else "conditional_fit"
        if name == "del_e0":
            return "eV", "delta_E0_eV", role, None
        if name == "amp":
            return "dimensionless", None, "effective_amplitude" if role != "standard_error" else role, None
        if name == "dr" or name.startswith("dr_"):
            return "angstrom", "bond_length", role, None
        if name.startswith("u_") or name.startswith("sig2") or name == "sigma2":
            return "angstrom^2", "sigma2", role, None
    direct = {
        "n_paths_fit": ("dimensionless", None, "record_count", None),
        "k_window.0": ("angstrom^-1", None, "fit_condition", None),
        "k_window.1": ("angstrom^-1", None, "fit_condition", None),
        "r_window.0": ("angstrom", None, "fit_condition", None),
        "r_window.1": ("angstrom", None, "fit_condition", None),
        "kweight": ("dimensionless", None, "fit_condition", None),
        "fit_inputs.rbkg": ("angstrom", None, "fit_condition", None),
        "delta_E0_eV": ("eV", "delta_E0_eV", "conditional_fit", "delta_E0_err"),
        "delta_E0_err": ("eV", "delta_E0_eV", "standard_error", None),
        "amplitude_S02": ("dimensionless", None, "effective_amplitude", "amplitude_err"),
        "effective_amplitude": ("dimensionless", None, "effective_amplitude", "amplitude_err"),
        "amplitude_err": ("dimensionless", None, "standard_error", None),
        "s02_fixed": ("dimensionless", None, "calibration_denominator", None),
        "s02_assumed": ("dimensionless", None, "model_assumption", None),
        "quantity_summary.calibration.record.value": ("dimensionless", None, "calibration_denominator", "standard_error"),
        "quantity_summary.calibration.record.standard_error": ("dimensionless", None, "standard_error", None),
    }
    return direct.get(path)


def build_quantity_catalog(fit, verdict):
    catalog = {}
    eligibility = ((fit.get("validation") or {}).get("quantity_eligibility") or {}).get("quantities", {})
    not_quotable = set(fit.get("not_quotable_quantities") or [])

    def visit(value, path="", parent=None, ancestors=()):
        if isinstance(value, dict):
            for key, child in value.items():
                visit(child, (path + "." if path else "") + key, value, ancestors + (value,))
        elif isinstance(value, list):
            for index, child in enumerate(value):
                visit(child, path + "." + str(index), value, ancestors)
        elif _finite(value) and (rule := _rules(path)):
            unit, quantity, role, error_key = rule
            reasons, limitations = [], []
            error = parent.get(error_key) if error_key and isinstance(parent, dict) else None
            if role == "conditional_fit" and (error_key is None or error is None):
                error = (fit.get("parameter_errors") or {}).get(path.split(".")[-1])
                if path == "delta_E0_eV":
                    error = (fit.get("parameter_errors") or {}).get("del_e0", error)
            if path == 'params.amp':
                error=(fit.get('parameter_errors') or {}).get('amp')
            if role == "conditional_fit" and (not _finite(error) or error < 0):
                reasons.append("conditional_standard_error_unavailable")
            if quantity in not_quotable and role not in {"reference_structure", "amplitude_proxy"} and not path.startswith("quantity_summary.groups."):
                reasons.append("not_quotable_quantity")
            if quantity and quantity in eligibility and eligibility[quantity].get("supported") is not True:
                reasons.extend(eligibility[quantity].get("reasons") or ["quantity_unsupported"])
            if verdict == "reject":
                reasons.append("gate_rejected")
            ms = any(a.get("scattering_type") == "multiple" for a in ancestors if isinstance(a, dict))
            if ms and quantity in {"bond_length", "coordination_number"}:
                reasons.append("ms_effective_length_is_not_pair_distance_or_cn")
            if role == "amplitude_proxy":
                reasons.append("amplitude_proxy_is_not_coordination_measurement")
            if role == "model_assumption":
                reasons.append("declared_assumption_not_independently_calibrated")
            if role in {"fit_condition", "record_count"}:
                reasons.append("analysis_setting_or_record_count_not_structural_measurement")
            if role == "calibrated_amplitude_ratio" or (quantity == "coordination_number" and role == "standard_error"):
                cn_parent = next((a for a in reversed(ancestors) if isinstance(a, dict) and "status" in a and "kind" in a), {})
                status = cn_parent.get("status")
                if status not in {"conditional", "conditional_provisional"}:
                    reasons.append("calibration_not_usable")
                if status == "conditional_provisional":
                    reasons.append("calibration_independently_unreviewed")
                if role == "calibrated_amplitude_ratio" and (not _finite(error) or error < 0):
                    reasons.append("propagated_cn_standard_error_unavailable")
                limitations.append(cn_parent.get("reason") or "Conditional amplitude ratio, not free occupancy refinement.")
                limitations.append(cn_parent.get("uncertainty_scope") or "Calibration transferability is not established by this report.")
            if role == "standard_error" and value < 0:
                reasons.append("invalid_standard_error")
            if role == "reference_structure":
                limitations.append("Fixed CIF input/model definition; not a measured population or fitted distance.")
            elif role == "effective_ms_length":
                limitations.append("Effective MS path length; not a pair distance or coordination number.")
            elif role in {"effective_amplitude", "calibration_denominator"}:
                limitations.append("Amplitude/denominator under the declared model; not an independent S0^2 measurement of this sample.")
            elif role == "model_assumption":
                limitations.append("Declared fixed assumption, not an independently reviewed attenuation calibration or measured coordination.")
            elif role in {"fit_condition", "record_count"}:
                limitations.append("Recorded analysis setting or selected-path count, not a fitted structural measurement; no measurement standard error applies.")
            elif quantity:
                limitations.append("Conditional on this model and preprocessing; not independent structural accuracy certification.")
            catalog[path] = dict(value=value, unit=unit, quantity=quantity, role=role,
                supported=not reasons, reasons=list(dict.fromkeys(reasons)),
                standard_error=error if _finite(error) and error >= 0 else None,
                limitations=list(dict.fromkeys(limitations)))

    visit(fit)
    return catalog
