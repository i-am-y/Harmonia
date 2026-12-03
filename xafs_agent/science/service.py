"""Canonical scientific entry points used by local and server integrations."""
import copy
from pathlib import Path
from . import VERSION, backend
from .scientific_fit import DEFAULTS, run_fit, inventory
from .scientific_quality import fitted_path_tail, model_review
from .scientific_protocol import preflight, ScientificInputError
from .integrity import nonfinite_paths
from .quantities import quantity_summary, validate_calibration
from .calibration import resolve as resolve_calibration, validate_candidate, POLICIES

APPLICATION_DEFAULTS = dict(sites='all', disorder='independent_atoms', distance_model='isotropic')

def options(config=None, protocol='scientific-ss'):
    supplied = dict(config or {})
    from .l1_contract import validate_requested_quantities
    if 'requested_quantities' in supplied:
        supplied['requested_quantities'] = list(validate_requested_quantities(supplied['requested_quantities']))
    if supplied.get('disorder') == 'primary_shell_variances' and supplied.get('distance_model') == 'bond_types':
        raise ValueError('Primary-shell bond-distance combination is diagnostic-only and not released')
    unknown = set(supplied) - set(DEFAULTS)
    if unknown:
        raise ValueError('Unknown scientific options: ' + ', '.join(sorted(unknown)))
    if supplied.get('bounded_fit_profile') is not None:
        from .bounded_fit import PROFILE
        if supplied['bounded_fit_profile'] != PROFILE:
            raise ValueError('Unknown bounded fit profile')
    if type(supplied.get('strict_fit_window', False)) is not bool:
        raise ValueError('strict_fit_window must be a boolean')
    if protocol not in {'scientific-ss', 'scientific-ss-ms'}:
        raise ValueError('Unsupported scientific fit protocol')
    if supplied.get('identifiability_policy','reject') not in ('reject','diagnostic_only'):
        raise ValueError('Unknown identifiability_policy')
    from .feff_execution import validate_timeout
    validate_timeout(supplied.get('feff_timeout_seconds',DEFAULTS['feff_timeout_seconds']))
    from .feff_generation import validate_policy
    validate_policy(supplied.get('feff_engine_policy', DEFAULTS['feff_engine_policy']))
    from .model_catalog import resolve as resolve_model
    resolve_model(None,supplied,protocol)  # validate host model allowlist
    if supplied.get('calibration_policy', 'auto_conditional') not in POLICIES:
        raise ValueError('Unknown calibration_policy')
    if supplied.get('calibration_standard') is not None:
        from .standard_calibration import validate_recipe
        validate_recipe(supplied['calibration_standard'], explicit=True)
        if any(supplied.get(k) is not None for k in ('calibration_record','conditional_calibration_record','fit_s02')):
            raise ValueError('A foil recipe cannot be combined with another calibration denominator')
    if supplied.get('conditional_calibration_record') is not None:
        if supplied.get('calibration_record') is not None:
            raise ValueError('Conflicting calibration records')
        record=validate_candidate(supplied['conditional_calibration_record'])
        if supplied.get('fit_s02') is not None and supplied['fit_s02']!=record['value']:
            raise ValueError('fit_s02 conflicts with conditional calibration record')
        supplied['fit_s02']=record['value']
    if supplied.get('calibration_record') is not None:
        record=validate_calibration(supplied['calibration_record'])
        if supplied.get('fit_s02') is not None and supplied['fit_s02']!=record['value']:
            raise ValueError('fit_s02 conflicts with reviewed calibration record')
        supplied['fit_s02']=record['value']
    configured=dict(DEFAULTS, **{**APPLICATION_DEFAULTS, **supplied,
                           'paths': 'ss' if protocol == 'scientific-ss' else 'ss_ms'})
    from .audit_profiles import resolve_profile
    resolve_profile(dict(schema_version='xafs-fit-v4',scientific_model=configured))
    return configured

def list_paths(arguments, config=None, protocol='scientific-ss'):
    from .model_catalog import resolve as resolve_model
    config,protocol,selection=resolve_model(arguments.get('model_id'),config,protocol)
    cfg = options(config, protocol)
    limit = float(arguments.get('r_max', 4.0))
    if not 0 < limit <= 20:
        raise ValueError('r_max must be positive and at most 20 angstrom')
    cfg['candidate_rmax'] = max(cfg['candidate_rmax'], limit)
    rows, structure = inventory(arguments, cfg, backend)
    visible = sorted((r for r in rows if r['reff'] <= limit), key=lambda r: (r['reff'], r['site_index']))
    shells = [dict(path_file=r['path_file'], path_label=r['label'], site_index=r['site_index'],
                   site_weight=r['site_weight'], R_eff=r['reff'], backscatterer=r['backscatterer'],
                   degeneracy=r['degen'], scattering='single' if r['nleg']==2 else 'multiple') for r in visible]
    generations=[]
    for receipt in structure.get('feff_generations',[]):
        info={k:copy.deepcopy(receipt.get(k)) for k in ('status','policy','selected_engine','fallback_used',
              'cif_sha256','absorber','edge','site_index','site_weight','cluster_size','rng_seed','larch_version')}
        info['attempts']=[{**{k:copy.deepcopy(attempt.get(k)) for k in
            ('engine','status','input_path','input_sha256','execution','error','binaries')},
            'n_generated_path_files':len(attempt.get('path_files',[]))} for attempt in receipt.get('attempts',[])]
        if receipt.get('attempts'):
            work=Path(receipt['attempts'][0]['input_path']).parent
            if receipt['policy']=='feff8l_then_feff6l':work=work.parent
            recorded=work/'generation_receipt.json'
            if recorded.is_file():
                from .scientific_fit import digest
                info.update(generation_receipt_file=str(recorded),generation_receipt_sha256=digest(recorded))
        generations.append(info)
    return dict(absorber=arguments['absorber'], edge=arguments.get('edge', 'K'),
                absorber_sites=structure['sites'], shells=shells[:50],
                n_paths_total=len(rows), n_paths_in_range=len(shells), truncated=len(shells)>50,
                scientific_core_version=VERSION,
                model_selection=selection,
                feff_generations=generations,
                note='Geometric Reff is not phase-uncorrected Fourier R. Selection uses window contributions and CIF site weights.')

def normalize_result(result):
    fit = copy.deepcopy(result)
    for row in fit.get('shells', []):
        row['scattering_type'] = 'single'
    for row in fit.get('multiple_scattering_paths', []):
        row.update(scattering_type='multiple', effective_path_length_fit=row.get('bond_length_fit'),
                   coordination_number=None, coordination_number_err=None)
    fit['quotable_quantities'] = ['bond_length', 'sigma2', 'delta_E0_eV']
    fit['not_quotable_quantities'] = ['coordination_number']
    fit['coordination_number_derivation'] = 'CIF degeneracy * site weight * fitted amplitude / conditional S02; amplitude proxy only'
    cn_warning='CN is an amplitude proxy, not an independent coordination measurement; total CN error is unavailable.'
    if fit.get('s02_method')=='fixed_CIF_standard_amplitude':
        cn_warning='Standard CN is held at the supplied CIF multiplicity; actual standard phase and experimental transferability are unconfirmed.'
        fit['coordination_number_derivation']='Fixed standard CIF degeneracy including site weights; input assumption, not a fitted CN.'
    elif fit.get('s02_method')=='uncalibrated_effective_amplitude':
        cn_warning='Coordination number is unavailable without an eligible S02 denominator; no nominal 0.9 denominator is substituted.'
        fit['coordination_number_derivation']='No eligible amplitude denominator; CN is unavailable.'
    fit['uncertainty_warnings'] = list(dict.fromkeys(fit.get('uncertainty_warnings', []) + [
        cn_warning,
        'Conditional fit errors exclude structural, calibration and preprocessing systematics.',
        'Distance/disorder parameters are constrained by the scientific model; equal shell values are not independent evidence of equal structure.']))
    fit['normalization_version'] = VERSION
    fit['model_review'] = model_review(fit)
    covariance = fit.get('parameter_covariance') or {}
    errors = fit.get('parameter_errors') or {}
    fit['parameter_diagnostics'] = dict(covariance_finite=covariance.get('status') == 'available',
        missing_errors=[k for k,v in errors.items() if v is None],
        strong_correlations=(fit.get('model_review') or {}).get('high_correlations', []),
        correlation_threshold=fit['model_review']['correlation_threshold'],
        disorder_identifiability=fit['model_review']['disorder_identifiability'])
    fit['quantity_summary']=quantity_summary(fit)
    cal=fit['quantity_summary']['calibration']
    if cal['status'] in {'provisional_external', 'declared_reviewed_external'}:
        record=cal['record'];s=record['value'];se=record.get('standard_error')
        from .quantities import amplitude_ratio_uncertainty
        from .integrity import finite
        amp=fit.get('effective_amplitude',fit.get('amplitude_S02'))
        amp_se=(fit.get('parameter_errors') or {}).get('amp')
        for row in fit.get('shells',[]):
            deg=row.get('crystal_degeneracy')
            if finite(deg) and finite(amp):
                err=amplitude_ratio_uncertainty(deg,amp,amp_se,s,se)
                row.update(coordination_number=deg*amp/s,
                    coordination_number_err_conditional=err['fit_standard_error'],
                    coordination_number_err_calibration=err['calibration_standard_error'],
                    coordination_number_err=err['standard_error'],
                    cn_provenance=cal['status'],calibration_id=record['id'],
                    cn_uncertainty_scope='Conditional fit plus standard error; transfer/systematic errors excluded')
        fit['s02_method']='two_step_conditional' if cal['status']=='provisional_external' else 'two_step_reviewed'
        fit['calibration_applied']=dict(status=cal['status'],id=record['id'],value=s,standard_error=se,
            reference_exafs_sha256=record['reference_exafs_sha256'],review_status=record['review_status'])
        cn_values=[row.get('coordination_number') for row in fit.get('shells',[])]
        if finite(se) and all(finite(n) for n in cn_values):
            fit['cn_calibration_covariance']=[[a*b*(se/s)**2 for b in cn_values] for a in cn_values]
            fit['cn_calibration_covariance_shell_indices']=list(range(len(cn_values)))
        fit['conditional_quotable_quantities']=['quantity_summary.groups[].cn.value']
        # Preserve the ban on presenting per-path CN as independently measured occupancy.
        fit['coordination_number_derivation']='Fixed CIF degeneracy * fitted sample amplitude / external foil S02; conditional two-step ratio'
        fit['uncertainty_warnings']=[w for w in fit['uncertainty_warnings'] if not w.startswith('CN is an amplitude proxy,')]
        fit['uncertainty_warnings'].append('Two-step CN is conditional on fixed CIF and standard transferability; it is not independent occupancy validation. Calibration and sample fit errors are propagated; systematics remain excluded.')
    fit['uncertainty_warnings']=list(dict.fromkeys(fit['uncertainty_warnings']))
    return fit

def prepare_candidate(result):
    """Supply each optimizer candidate's full post-fit context before ranking."""
    result['fitted_path_tail'] = fitted_path_tail(result)
    result = normalize_result(result)
    result['scientific_core_version'] = VERSION
    return result


def fit(arguments, config=None, protocol='scientific-ss'):
    invalid = preflight(arguments)
    if invalid:
        return invalid
    try:
        from .model_catalog import resolve as resolve_model
        config,protocol,model_selection=resolve_model(arguments.get('model_id'),config,protocol)
        cfg=options(config, protocol)
        cfg,selection=resolve_calibration(arguments,cfg,protocol)
        if selection['status']=='host_standard_required':
            from .standard_calibration import calibrate
            cfg,selection=calibrate(arguments,cfg,protocol,selection,
                standard_fit=lambda a,c,p: fit(a,c,p))
        if cfg.get('calibration_record') is not None:
            validate_calibration(cfg['calibration_record'],arguments.get('absorber'),arguments.get('edge','K'))
            from .scientific_fit import digest
            if digest(backend.resolve_data_path(arguments['exafs_path']))==cfg['calibration_record']['reference_exafs_sha256'].lower():
                raise ValueError('Self-calibration is not an independent coordination validation')
        if cfg['bounded_fit_profile'] is not None and cfg.get('fit_s02') is not None:
            from .bounded_fit import S02
            from .integrity import finite
            from .scientific_protocol import VERSION as INTERFACE
            record=cfg.get('calibration_record') or cfg.get('conditional_calibration_record') or {}
            se=record.get('standard_error')
            if not S02[0]<=cfg['fit_s02']<=S02[1] or (record and (not finite(se) or not 0<=se<=.10)):
                raise ScientificInputError(dict(error='Calibration denominator or uncertainty outside the bounded profile',
                    error_code='s02_calibration_outside_profile',fit_ok=False,retryable=False,
                    scientific_interface_version=INTERFACE,bounded_fit_profile=cfg['bounded_fit_profile'],
                    required_s02=list(S02),max_s02_standard_error=.10))
        result = run_fit(arguments, cfg, backend=backend)
        result['fit_inputs'] = dict(arguments)
        result['fit_protocol'] = protocol
        result['model_selection'] = model_selection
        result['calibration_selection'] = selection
        if selection.get('workflow') is not None:
            result['calibration_workflow'] = copy.deepcopy(selection['workflow'])
        if 'optimization_selection' not in result:
            # Compatibility for externally supplied/native single candidates.
            result = prepare_candidate(result)
        result['scientific_core_version'] = VERSION
        bad = nonfinite_paths(result)
        if bad:
            raise ValueError('Non-finite fit output: ' + ', '.join(bad[:8]))
        return result
    except ScientificInputError as exc:
        return exc.payload

def observation(fit):
    excluded = {'curves', 'parameter_covariance', 'path_inventory', 'preprocessing', 'optimization_trials'}
    out = {k: copy.deepcopy(v) for k, v in fit.items() if k not in excluded}
    for key in ('shells', 'multiple_scattering_paths'):
        out[key] = [{k: v for k, v in row.items() if k not in {'geometry', 'parameter_expressions'}}
                    for row in out.get(key, [])]
    return out
