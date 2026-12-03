"""Conditional fit uncertainty in the same scale as Larch parameter stderr."""
import math
import numpy as np
from .covariance import validate_covariance, propagate

VERSION = 'conditional-covariance-v4.2'

def covariance_for_errors(result, names, errors):
    """Prefer Larch's scaled matrix; never assume outer covar is scaled.

    A version-compatible recovery from raw covar is allowed only when every
    diagonal has the same strictly positive SE**2 / variance ratio.
    Missing/invalid uncertainty remains unavailable, never zero-filled.
    """
    out=dict(names=list(names),matrix=None,version=VERSION,
             scope='conditional_model_fit_only',status='unavailable',source=None)
    if not names or any(errors.get(n) is None or not math.isfinite(errors[n]) or errors[n]<=0 for n in names):
        out['reason']='missing_or_nonpositive_parameter_standard_error'
        return out
    target=np.array([errors[n]**2 for n in names])
    details=getattr(result,'fit_details',None)
    candidates=[('fit_details.scaled_covar',getattr(details,'scaled_covar',None),getattr(details,'var_names',names)),
                ('scaled_covar',getattr(result,'scaled_covar',None),names),
                ('covar',getattr(result,'covar',None),names)]
    rejected=[]
    for source,value,order in candidates:
        if value is None: continue
        try:
            matrix=np.array(value,dtype=float)
            if list(order)!=list(names):
                idx=[list(order).index(n) for n in names];matrix=matrix[np.ix_(idx,idx)]
            if matrix.shape!=(len(names),len(names)) or not np.isfinite(matrix).all(): raise ValueError('shape_or_nonfinite')
            if not np.allclose(matrix,matrix.T,rtol=1e-8,atol=1e-14): raise ValueError('not_symmetric')
            if np.linalg.eigvalsh(matrix).min() < -1e-12*max(1.,float(np.max(np.diag(matrix)))): raise ValueError('not_positive_semidefinite')
            diagonal=np.diag(matrix)
            if np.any(diagonal<=0): raise ValueError('nonpositive_variance')
            scale=1.
            if not np.allclose(diagonal,target,rtol=1e-7,atol=0):
                if source!='covar': raise ValueError('scaled_matrix_stderr_mismatch')
                ratios=target/diagonal;scale=float(np.median(ratios))
                if not np.allclose(ratios,scale,rtol=1e-7,atol=0): raise ValueError('inconsistent_raw_variance_ratios')
                matrix*=scale
                source='covar_rescaled_by_verified_stderr_ratio'
            checked=validate_covariance(dict(names=list(names),matrix=matrix.tolist(),status='available'),errors,list(names))
            if checked['status']!='available': raise ValueError(','.join(checked['reasons']))
            out.update(matrix=matrix.tolist(),status='available',source=source,applied_variance_scale=scale)
            if rejected: out['rejected_candidates']=rejected
            return out
        except (ValueError,TypeError,np.linalg.LinAlgError) as exc:
            rejected.append(dict(source=source,reason=str(exc)))
    out.update(reason='no_covariance_consistent_with_parameter_errors',rejected_candidates=rejected)
    return out

def propagated_error(coefficients, covariance):
    """Linear propagation with cross covariance; None is not a zero error."""
    return propagate(coefficients, covariance)
