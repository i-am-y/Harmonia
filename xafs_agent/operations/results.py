"""Versioned presentation contract; does not modify the numerical physics gate."""
import math

RESULT_VERSION = 'research-result-1'
EVALUATION_POLICY = {'version': 'reference-cn-relative-20pct-v1',
                     'cn_relative_tolerance': 0.20,
                     'boundary': 'inclusive',
                     'scope': 'reference benchmark only; not the physical acceptance gate'}


def evaluate_cn(value, reference, *, assessable=True):
    if not assessable or any(isinstance(x, bool) or not isinstance(x, (int, float))
                            or not math.isfinite(x) for x in (value, reference)) or reference <= 0:
        return dict(status='unresolved', relative_error=None, policy=EVALUATION_POLICY)
    error = abs(value-reference)/reference
    return dict(status='pass' if error <= .20 + 1e-12 else 'fail',
                relative_error=error, policy=EVALUATION_POLICY)


def quantity(value, unit, error=None, *, scope=None, method=None, reason=None):
    valid = isinstance(error, (int, float)) and not isinstance(error, bool) and math.isfinite(error) and error >= 0
    return dict(value=value, unit=unit, uncertainty=error if valid else None,
                uncertainty_type='standard_error' if valid else None,
                uncertainty_method=method or ('reported_fit_standard_error' if valid else None),
                uncertainty_scope=scope,
                missing_reason=None if valid else reason or 'not_reported_by_source')


def summarize_result(result):
    stages = result.stage_status or {}
    execution = ('failed' if result.status == 'failed' else 'partial'
                 if result.status == 'partial' or any(s.get('state') in {'failed','partial'} for s in stages.values())
                 else 'completed')
    verdict = result.fit_verdict
    scientific = {'good':'accepted', 'acceptable':'accepted_with_caveats',
                  'caveat':'accepted_with_caveats', 'reject':'physical_reject'}.get(verdict, 'unresolved')
    if result.status == 'qualitative':
        scientific = 'not_applicable_qualitative'
    if result.review_status in {'unresolved','incomplete'} and scientific.startswith('accepted'):
        scientific = 'unresolved'
    quantities = {}
    fit = result.exafs_fit_data or {}
    for name, key, err, unit in [('amplitude','amplitude_S02','amplitude_err','1'),
                               ('delta_E0','delta_E0_eV','delta_E0_err','eV')]:
        if key in fit:
            quantities[name] = quantity(fit[key], unit, fit.get(err), scope='conditional_model_fit_only')
    for i, shell in enumerate(fit.get('shells', [])):
        for name, key, err, unit in [('CN','coordination_number','coordination_number_err','1'),
                                   ('R','bond_length_fit','bond_length_err','angstrom'),
                                   ('sigma2','sigma2','sigma2_err','angstrom^2')]:
            if key in shell:
                proxy = name == 'CN' and shell.get('cn_provenance') == 'effective_amplitude_proxy'
                quantities[f'shell_{i+1}.{name}'] = quantity(shell[key], unit, shell.get(err),
                    scope=shell.get('cn_uncertainty_scope') if name == 'CN' else shell.get('uncertainty_scope'),
                    method=shell.get('sigma2_uncertainty_method') if name == 'sigma2' else None,
                    reason='not_an_independent_CN_measurement' if proxy else None)
    from ..graph.quantity_catalog import build_quantity_catalog, VERSION as QUANTITY_CATALOG_VERSION
    catalog = build_quantity_catalog(fit, verdict)
    for i, shell in enumerate(fit.get('shells', [])):
        for name, key in [('CN', 'coordination_number'), ('R', 'bond_length_fit'), ('sigma2', 'sigma2')]:
            exported = quantities.get(f'shell_{i+1}.{name}')
            if exported is not None:
                exported['reporting_qualification'] = catalog.get(f'shells.{i}.{key}')
    return dict(version=RESULT_VERSION, execution_status=execution, scientific_status=scientific,
                physical_verdict=verdict, review_status=result.review_status, quantities=quantities,
                calibration=fit.get('calibration_applied') or fit.get('calibration_selection'),
                quantity_summary=fit.get('quantity_summary'),
                quantity_catalog_version=QUANTITY_CATALOG_VERSION, quantity_catalog=catalog,
                task_contract=result.task_contract,
                benchmark_policy=EVALUATION_POLICY)
