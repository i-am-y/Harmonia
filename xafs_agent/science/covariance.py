"""Shared validation of imported and generated conditional covariance."""
import math
import numpy as np

VERSION = 'covariance-contract-1.0'


def validate_covariance(covariance, errors=None, parameter_names=None):
    def result(status, reasons):
        return dict(version=VERSION, status=status, reasons=reasons)
    if covariance is None or covariance == {}:
        return result('unavailable', ['covariance_missing'])
    if not isinstance(covariance, dict):
        return result('invalid', ['covariance_not_object'])
    names = covariance.get('names', [])
    if not isinstance(names, list) or any(not isinstance(n, str) or not n for n in names) or len(set(names)) != len(names):
        return result('invalid', ['covariance_names_invalid'])
    matrix = covariance.get('matrix')
    if matrix is None:
        return result('invalid' if covariance.get('status') == 'available' else 'unavailable', ['covariance_matrix_missing'])
    if covariance.get('status') != 'available':
        return result('invalid', ['covariance_matrix_conflicts_with_status'])
    if parameter_names is not None and set(names) != set(parameter_names):
        return result('invalid', ['covariance_parameter_names_mismatch'])
    try:
        # Numeric strings and booleans are not canonical scientific numbers.
        if not isinstance(matrix, list) or any(not isinstance(r, list) for r in matrix):
            return result('invalid', ['covariance_matrix_not_numeric_array'])
        if any(isinstance(v, bool) or not isinstance(v, (int, float)) for r in matrix for v in r):
            return result('invalid', ['covariance_matrix_not_numeric_array'])
        m = np.asarray(matrix, dtype=float)
        if not names or m.shape != (len(names), len(names)):
            return result('invalid', ['covariance_shape_mismatch'])
        if not np.isfinite(m).all():
            return result('invalid', ['covariance_nonfinite'])
        if not np.allclose(m, m.T, rtol=1e-8, atol=1e-14):
            return result('invalid', ['covariance_not_symmetric'])
        diagonal = np.diag(m)
        if np.any(diagonal <= 0):
            return result('invalid', ['covariance_nonpositive_variance'])
        scale = float(np.max(diagonal))
        if np.linalg.eigvalsh(m).min() < -1e-10 * scale:
            return result('invalid', ['covariance_not_positive_semidefinite'])
        if errors is not None:
            if not isinstance(errors, dict):
                return result('invalid', ['parameter_errors_not_object'])
            missing = []
            for i, n in enumerate(names):
                se = errors.get(n)
                if se is None:
                    missing.append(n)
                    continue
                if isinstance(se, bool) or not isinstance(se, (int, float)) or not math.isfinite(se) or se < 0:
                    return result('invalid', ['parameter_standard_error_invalid:' + n])
                if not math.isclose(diagonal[i], se**2, rel_tol=1e-7, abs_tol=0):
                    return result('invalid', ['covariance_stderr_mismatch:' + n])
            if missing:
                return result('unavailable', ['parameter_standard_errors_missing:' + ','.join(missing)])
        return result('available', [])
    except (ValueError, TypeError, OverflowError, np.linalg.LinAlgError):
        return result('invalid', ['covariance_malformed'])


def propagate(coefficients, covariance):
    """Fail closed on malformed imported uncertainty; never substitute zero."""
    if not isinstance(coefficients, dict) or validate_covariance(covariance)['status'] != 'available':
        return None
    names = covariance['names']
    if any(n not in names for n, v in coefficients.items() if v):
        return None
    try:
        g = np.array([coefficients.get(n, 0.) for n in names], dtype=float)
        if not np.isfinite(g).all():
            return None
        matrix = np.asarray(covariance['matrix'], dtype=float)
        variance = float(g @ matrix @ g)
        tolerance = 1e-10 * float(np.max(np.diag(matrix))) * float(g @ g)
        return math.sqrt(max(0., variance)) if math.isfinite(variance) and variance >= -tolerance else None
    except (TypeError, ValueError, OverflowError):
        return None
