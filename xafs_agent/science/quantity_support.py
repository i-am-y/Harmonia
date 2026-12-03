"""Requested-quantity eligibility before same-domain residual ranking."""
from .covariance import validate_covariance
from .integrity import finite
from .quantities import quantity_summary, linear_coefficients, conditional_se

QUANTITIES = {'bond_length', 'coordination_number', 'sigma2', 'delta_E0_eV'}
VERSION = 'requested-quantity-support-1.0'


def assess(fit, gate, requested):
    checks = {}
    if gate.get('verdict') == 'reject':
        return dict(version=VERSION, all_supported=False, quantities={q:dict(supported=False,reasons=['gate_rejected']) for q in requested})
    errors=fit.get('parameter_errors') or {};params=fit.get('params') or {}
    cov=fit.get('parameter_covariance') or {}
    uncertainty=validate_covariance(cov,errors,list(params))
    summary=quantity_summary(fit)
    review=gate.get('model_review') or {}
    convergence_unverified='omitted_fitted_paths_exceed_screening_tolerance' in review.get('notes',[]) or 'postfit_path_tail_not_assessable' in review.get('notes',[])
    for q in requested:
        reasons=[]
        if uncertainty['status']!='available': reasons.append('validated_parameter_uncertainty_unavailable')
        if convergence_unverified: reasons.append('path_coverage_requires_convergence_review')
        if q=='bond_length':
            if not summary['groups'] or any(not finite(g['distance']['cif_weighted_mean']) or g['distance']['conditional_standard_error'] is None for g in summary['groups']):
                reasons.append('distance_definition_or_conditional_error_unavailable')
        elif q=='coordination_number':
            if not summary['groups'] or any(g['cn']['status']!='conditional' or g['cn']['standard_error'] is None for g in summary['groups']):
                reasons.append('independently_reviewed_calibration_and_propagated_CN_error_required')
        elif q=='sigma2':
            for row in fit.get('shells',[])+fit.get('multiple_scattering_paths',[]):
                coeff=linear_coefficients((row.get('parameter_expressions') or {}).get('sigma2'),list(params))
                if conditional_se(coeff,cov) is None:
                    reasons.append('disorder_conditional_error_unavailable');break
        elif q=='delta_E0_eV' and (not finite(errors.get('del_e0')) or errors['del_e0']<0):
            reasons.append('energy_shift_standard_error_unavailable')
        checks[q]=dict(supported=not reasons,reasons=reasons,
            scope='Conditional model/uncertainty support only; no independent structural accuracy certification')
    return dict(version=VERSION,all_supported=all(c['supported'] for c in checks.values()),quantities=checks)
