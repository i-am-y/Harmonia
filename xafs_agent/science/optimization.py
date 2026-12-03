"""Bounded initialization ledger and same-domain qualification-first selection.

Initializations are correlated numerical attempts on one spectrum, never
independent experiments. This module uses no sample labels or reference truth.
"""
import copy
import hashlib
import json
import math

from .integrity import finite, nonfinite_paths

VERSION = 'xafs-optimization-selection-v1'
INITIALIZATIONS = ((.8, 1., 0., .003), (.8, 0., -.02, .006), (.8, 0., .02, .001))
POLICY = ('Among converged, complete candidates in one verified fit domain, '
    'prefer those passing the unchanged physical gates and all requested-quantity '
    'checks, then rank by same-domain RF and initialization index. If none qualifies, '
    'return an explicitly unresolved or rejected diagnostic candidate. Retain the '
    'unfiltered finite-RF minimum and every trial; no reference-answer selection.')


def json_safe(value):
    """Represent invalid numeric outputs explicitly in a strictly JSON ledger."""
    if isinstance(value, float) and not math.isfinite(value):
        return {'invalid_numeric': str(value), 'original_type': 'float'}
    if isinstance(value, dict):
        return {k: json_safe(v) for k, v in value.items()}
    if isinstance(value, (list, tuple)):
        return [json_safe(v) for v in value]
    return copy.deepcopy(value)


def identity(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        allow_nan=False).encode('utf-8')).hexdigest()


def select_trials(ledger, common, prepare):
    """Audit full candidate contexts; a diagnostic return is not an adoption."""
    from .gate import validate_scientific
    from .quantity_support import assess
    requested = common['scientific_model']['requested_quantities']
    available, qualified, nonrejected = [], [], []
    for trial in ledger:
        native = trial.get('raw_result')
        if native is None:
            continue
        rf = (native.get('fit_statistics') or {}).get('r_factor')
        trial['r_factor'] = rf if finite(rf) and rf >= 0 else None
        trial['same_domain_verified'] = False
        try:
            for key in ('k_window', 'r_window', 'kweight', 'input_provenance'):
                if key in native and native[key] != common[key]:
                    raise ValueError('Trial context conflicts with the common fit domain: ' + key)
            curves = native.get('curves') or {}
            processed = dict(data_k=curves.get('data_k'), data_chi=curves.get('data_chi'))
            if identity(json_safe(processed)) != common['fit_domain']['processed_data_sha256']:
                raise ValueError('Trial observed curves conflict with the common fit domain')
            trial['same_domain_verified'] = True
            candidate = {**copy.deepcopy(native), **copy.deepcopy(common)}
            candidate.update(amplitude_S02=native['params']['amp'],
                effective_amplitude=native['params']['amp'],
                amplitude_err=native['parameter_errors'].get('amp'),
                delta_E0_eV=native['params']['del_e0'],
                delta_E0_err=native['parameter_errors'].get('del_e0'))
            bad = nonfinite_paths(candidate)
            if bad:
                raise ValueError('Non-finite candidate output: ' + ', '.join(bad[:8]))
            candidate = prepare(candidate)
            gate = validate_scientific(candidate)
            support = assess(candidate, gate, requested)
            trial.update(result=candidate, result_sha256=identity(candidate),
                gate=gate, requested_quantity_eligibility=support,
                qualified=bool(native.get('fit_ok') is True and gate['verdict'] != 'reject'
                    and support['all_supported']))
            available.append(trial)
            if native.get('fit_ok') is True and gate['verdict'] != 'reject':
                nonrejected.append(trial)
            if trial['qualified']:
                qualified.append(trial)
        except (ValueError, KeyError, TypeError, ArithmeticError) as exc:
            trial.update(status='invalid_result', qualified=False,
                errors=[dict(stage='candidate_audit', code=type(exc).__name__, message=str(exc))])
        trial['raw_result'] = json_safe(native)
        trial['raw_result_sha256'] = identity(trial['raw_result'])
    finite_trials = [t for t in ledger if t.get('same_domain_verified')
        and finite(t.get('r_factor')) and t['r_factor'] >= 0]
    rank = lambda t: (t['r_factor'], t['initialization_index'])
    unconstrained = min(finite_trials, key=rank) if finite_trials else None
    pool = qualified or nonrejected or [t for t in available if finite(t.get('r_factor'))]
    selected = min(pool, key=rank) if pool else None
    state = ('qualified' if qualified else 'quantity_unresolved' if nonrejected
        else 'rejected' if selected else 'execution_failed')
    reason = {'qualified': 'minimum_RF_among_complete_physically_nonrejected_requested_supported_trials',
        'quantity_unresolved': 'no_trial_supports_all_requested_quantities; diagnostic_return_only',
        'rejected': 'no_complete_converged_physically_nonrejected_trial; diagnostic_return_only',
        'execution_failed': 'no_complete_assessable_trial'}[state]
    selection = dict(schema_version=VERSION, policy=POLICY, status=state,
        requested_quantities=requested, requested_quantities_supported=bool(qualified),
        unconstrained_min_rf_trial_id=unconstrained['trial_id'] if unconstrained else None,
        unconstrained_min_rf=unconstrained['r_factor'] if unconstrained else None,
        returned_trial_id=selected['trial_id'] if selected else None,
        adopted_trial_id=selected['trial_id'] if qualified else None,
        returned_candidate_reason=reason, trial_count=len(ledger),
        same_domain_verified=True, distinct_input_spectra=1,
        fit_domain=common['fit_domain'], fit_domain_sha256=identity(common['fit_domain']),
        excluded_domain_trial_ids=[t['trial_id'] for t in ledger
            if t.get('raw_result') is not None and not t.get('same_domain_verified')],
        initialization_results_are_not_independent_experiments=True,
        candidates=[{k:copy.deepcopy(t[k]) for k in ('trial_id', 'status', 'r_factor',
            'qualified', 'requested_quantity_eligibility', 'errors') if k in t} |
            {'physical_verdict':(t.get('gate') or {}).get('verdict')} for t in ledger])
    if selected is None:
        result = dict(common, fit_ok=False, error='No complete assessable optimization trial',
            error_code='optimization_all_failed', error_stage='optimization',
            retryable=False, retry_hints=['Review the recorded execution errors; no physical acceptance was established.'])
    else:
        result = copy.deepcopy(selected['result'])
    result.update(optimization_trials=json_safe(ledger), optimization_selection=selection,
        optimization_selection_policy=POLICY)
    return result
