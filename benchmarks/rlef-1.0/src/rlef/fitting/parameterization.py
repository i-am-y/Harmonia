"""Frozen binding contract for standard first-shell S02 calibration."""

import hashlib
import json


CALIBRATION_PARAMETERIZATION = {
    "version": 1,
    "scope": "first_shell_calibration",
    "S02": "one global free parameter",
    "coordination": "fixed original CIF degeneracy and absorber site weights",
    "deltaR": "independent free parameter for every FEFF path",
    "sigma2": "independent free parameter for every FEFF path",
    "deltaE0": "shared by scattering chemical element across all absorber sites",
    "different_scattering_elements": "independent deltaE0 parameters",
    "free_parameter_count": "1 + 2 * path_count + distinct_scattering_element_count",
    "target_parameterization": "unchanged independent amplitude, deltaR, sigma2, deltaE0 per path; fixed S02",
}


def calibration_parameterization_sha256():
    return hashlib.sha256(
        json.dumps(
            CALIBRATION_PARAMETERIZATION,
            sort_keys=True,
            ensure_ascii=False,
            separators=(",", ":"),
            allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


def validate_calibration_parameterization(record):
    """Reject obsolete or incomplete S02 records rather than mixing fit contracts."""
    if (
        record.get("calibration_parameterization") != CALIBRATION_PARAMETERIZATION
        or record.get("calibration_parameterization_sha256")
        != calibration_parameterization_sha256()
    ):
        raise ValueError(
            "S02 calibration must use the current first-shell parameterization: "
            "deltaE0 shared by scattering element, with independent path deltaR "
            "and sigma2. Recompute older calibration records."
        )
