"""First-order S0² calibration propagation, separate from conditional errors.

Assumes independent reference/sample measurements, small calibration errors,
and N proportional to 1/S0². This does not include model/systematic errors.
"""

import math


def nonnegative_finite(value):
    return (isinstance(value, (int, float)) and not isinstance(value, bool)
            and math.isfinite(value) and value >= 0)


def coordination_uncertainty(n, conditional_err, s02, s02_err):
    if not math.isfinite(n) or not math.isfinite(s02) or s02 <= 0:
        raise ValueError("N must be finite and S0² must be finite and positive")
    conditional = conditional_err if nonnegative_finite(conditional_err) else None
    calibration = (abs(n) * s02_err / s02
                   if nonnegative_finite(s02_err) else None)
    combined = (math.hypot(conditional, calibration)
                if conditional is not None and calibration is not None else None)
    return {"coordination_number_err_conditional": conditional,
            "coordination_number_err_calibration": calibration,
            "coordination_number_err": combined,
            "coordination_number_err_method": (
                "first_order_independent_calibration" if combined is not None
                else "incomplete_uncertainty")}


def calibration_covariance(coordination_numbers, s02, s02_err):
    """Shared calibration covariance ONLY; never the total shell covariance."""
    if not nonnegative_finite(s02_err):
        return None
    if not math.isfinite(s02) or s02 <= 0:
        raise ValueError("S0² must be finite and positive")
    relative_variance = (s02_err / s02) ** 2
    return [[a * b * relative_variance for b in coordination_numbers]
            for a in coordination_numbers]
