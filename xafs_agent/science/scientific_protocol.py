"""Versioned scientific evaluation contract; no edits to frozen training tools."""
import copy
import hashlib
import json
import math

VERSION='scientific-interface-v4.5-task-qualified-optimization'

class ScientificInputError(ValueError):
    def __init__(self,payload):
        self.payload=payload
        super().__init__(payload['error'])

def budget(arguments,n_variables,minimum=False):
    kmin=float(arguments.get('kmin',2.));kmax=float(arguments.get('kmax',12.))
    rmin=float(arguments.get('rmin',1.));rmax=float(arguments.get('rmax',3.))
    if not all(math.isfinite(x) for x in [kmin,kmax,rmin,rmax]) or kmin>=kmax or rmin<0 or rmin>=rmax:
        raise ValueError('Invalid finite ordered k/R window')
    nind=1+2*(kmax-kmin)*(rmax-rmin)/math.pi
    return dict(n_independent=nind,n_variables=n_variables,count_scope='model_lower_bound' if minimum else 'selected_model_exact',
                effective_k_window=[kmin,kmax],r_window=[rmin,rmax],
                required_relation='N_ind > N_variables',sufficient=nind>n_variables,
                note='Necessary information budget only; does not establish identifiability or fit quality.')

def budget_failure(details):
    return dict(error=f"Model needs {'at least ' if details['count_scope']=='model_lower_bound' else ''}{details['n_variables']} parameters but N_ind={details['n_independent']:.3f}; choose a simpler model or justified wider data range",
        error_code='insufficient_information',fit_ok=False,scientific_interface_version=VERSION,parameter_budget=details,
        retry_hints=['Keep N_ind = 1 + 2*(kmax-kmin)*(rmax-rmin)/pi strictly above the model parameter count, using the supported data range.',
            'Only widen k/R when data quality and structural coverage justify it. kweight and rbkg do not increase this information count. Model constraints are fixed by the evaluation protocol; do not invent new tool arguments or reduce parameters silently.'])

def preflight(arguments):
    if arguments.get('s02_override') and float(arguments['s02_override'])!=0:
        return dict(error='On-the-fly S0^2 override is unavailable; configure an independently reviewed calibration outside the tool',
            error_code='unsupported_calibration',fit_ok=False,scientific_interface_version=VERSION,
            retry_hints=['Do not tune S0^2 to pass a gate. Use an externally reviewed calibration setting or explicitly report uncalibrated amplitude proxies.'])
    if arguments.get('foil_path'):
        return dict(error='Use an independently reviewed calibration; automatic foil fitting is not enabled',
            error_code='unsupported_calibration',fit_ok=False,scientific_interface_version=VERSION,
            retry_hints=['Automatic foil_path calibration is unavailable in this protocol. If scientifically appropriate, explicitly propose a sample fit without foil arguments and report amplitude/CN as conditional proxies.',
                'An independently reviewed calibration must be supplied outside this tool. Do not self-calibrate a spectrum against itself or invent S0^2 to improve acceptance.'])
    try: b=budget(arguments,4,minimum=True)
    except (ValueError,TypeError): return None  # normal backend input validation handles invalid ranges
    # Every supported scientific model has amplitude, E0, >=1 distance and >=1 disorder parameter.
    # A past exact count may change with selected paths; it must NOT be reused as an exact next count.
    return budget_failure(b) if not b['sufficient'] else None

def tool_contract(legacy_tools,protocol,options):
    tools=copy.deepcopy(legacy_tools)
    if protocol=='legacy': return tools
    for tool in tools:
        f=tool['function'];name=f['name']
        if name=='fit_exafs':
            f['description']=('Fit EXAFS with the fixed scientific protocol '+protocol+'. Rmin/rmax are Fourier-transform fitting bounds, not hard geometric FEFF Reff selection bounds. '
                'Paths are selected by their contributions inside the fitted window, retaining nearest single-scattering spheres. Changing R bounds does not guarantee removal of a geometrical path. '
                f"Model options: {json.dumps(options,sort_keys=True)}. Shared amplitude, E0, distance and constrained disorder parameters are fitted; the parameter count depends on the selected model (typically 4 for one element, 5 for two elements with independent_atoms and isotropic distance). "
                'Require N_ind = 1 + 2*Delta_k*Delta_R/pi > parameter count; this is necessary, not sufficient. Returns fit_id, exact parameter_budget, conditional parameter errors and model assumptions. '
                'No on-the-fly foil fitting. The host automatically matches archived two-step calibration by input identity and model. Read calibration_selection and quantity_summary: provisional two-step CN is conditional, not independently validated occupancy; missing uncertainty remains unknown.')
            props=f['parameters']['properties']
            for key in ['foil_path','foil_mu_col','foil_cif_path','s02_override']:
                props.pop(key,None)
            f['parameters']['required']=[n for n in f['parameters'].get('required',[]) if n in props]
            props['rmin']['description']='Lower Fourier-transform fit bound in Angstrom; not a geometric FEFF path cutoff.'
            props['rmax']['description']='Upper Fourier-transform fit bound in Angstrom; not a geometric FEFF path cutoff. Verify parameter budget before narrowing.'
        elif name=='list_exafs_paths':
            f['description']+=' Scientific protocol: these geometrical paths are context, not the final contribution-selected multi-site fitting inventory. FT peak positions need not equal geometric Reff. Do not directly equate these distances with R-window bounds.'
    return tools

def system_message(protocol,options):
    return dict(role='system',content=(
        'You are an EXAFS analysis agent using '+VERSION+'.\n'
        'First inspect list_exafs_paths for structural context, then propose fit_exafs, then validate_exafs_fit with the exact returned fit_id after EVERY attempt, including failed attempts. '
        'Use the current scientific tool descriptions. Fourier R fit bounds and geometric FEFF path distances are distinct; do not equate them. '
        f'Host-default fit protocol: {protocol}; options: {json.dumps(options,sort_keys=True)}. Explicit allowed model_id choices override only catalog model fields. '
        'Before choosing or shrinking a window check N_ind=1+2*Delta_k*Delta_R/pi > N_variables, using supported k data. Typical independent_atoms/isotropic fits have 4 parameters for a single element and 5 for two; inspect the exact returned parameter_budget. '
        'Narrowing R does not guarantee exclusion of a FEFF path, and may destroy identifiability. Change windows only for physical/data reasons; choose an allowed simpler or better justified model when diagnostics support it, otherwise report the limitation. '
        'The host owns S0^2 calibration. For identity-bound paired foil recipes it first fits and audits the fixed-CIF foil under the sample path/parameter model, then transfers its amplitude and standard error. The host may also apply compatible archived standards. You cannot choose foil paths or tune S0^2. Read calibration_selection, calibration_workflow and quantity_summary. When calibration is provisional_external, report conditional_provisional CN with fit/calibration uncertainty and unconfirmed transferability; never call it an independently validated measurement. Without an eligible denominator, S0^2 and CN remain unavailable; there is no implicit 0.9 fallback. '
        'Obey bound validation: good/acceptable -> report; caveat -> report with EVERY uncertainty/model warning; reject -> retry if justified within budget, otherwise explicitly state no accepted fit. '
        'Use only actually available uncertainties. Missing errors are unknown, never zero. Conditional standard errors omit systematic/model/calibration uncertainty; boundary-limited parameters need caveats. Never manufacture CN error bars or accept an older rejected fit. '
        'Read quantity_summary and failure_diagnostics. Split distances require matched reference definitions; never silently replace them by a mean. '
        'An uncalibrated CN proxy is not an independent CN failure. Algebraic rank deficiency cannot be repaired by claiming more independent points. '
        'If a failure needs unavailable host-side calibration, sample identity or a model outside the allowed catalog, explicitly report that limitation instead of repeatedly guessing windows.'))

def interface_record(tools,system):
    payload=dict(version=VERSION,tools=tools,system_message=system)
    payload['sha256']=hashlib.sha256(json.dumps(payload,sort_keys=True,ensure_ascii=False).encode('utf-8')).hexdigest()
    return payload

def scientific_validation(verdict,fit):
    """Replace legacy retry advice only; retain all numerical hard failures."""
    v=copy.deepcopy(verdict)
    v['scientific_interface_version']=VERSION
    from .failure_diagnostics import describe_failures
    v['failure_diagnostics']=describe_failures(fit,v)
    if not fit.get('error') and (v.get('diagnostics') or {}).get('failure_stage')!='input_integrity':
        from .quantities import quantity_summary
        v['quantity_summary']=quantity_summary(fit)
    elif (v.get('diagnostics') or {}).get('failure_stage')=='input_integrity': v['quantity_summary']=None
    if fit.get('error'):
        if fit.get('scientific_interface_version')==VERSION:
            v.update(error_code=fit.get('error_code'),retry_hints=fit.get('retry_hints',[]),
                     recommended_action='retry',instruction='No fit was produced by this attempt. Validate this failure, then propose a justified correction or explicitly stop.')
            if fit.get('retryable') is False:
                v.update(recommended_action='stop',retryable=False,
                    instruction='No fit was produced. Host-side input/calibration review is required; do not retry sample windows or substitute S02.')
            if fit.get('parameter_budget'): v['parameter_budget']=fit['parameter_budget']
        return v
    from .quantity_support import assess
    v['quantity_eligibility']=assess(fit,v,['bond_length','coordination_number','sigma2','delta_E0_eV'])
    v['parameter_budget']=fit.get('parameter_budget')
    audit=v.get('model_review') or {}
    warnings=v.setdefault('soft_warnings',[])
    for i,warning in enumerate(warnings):
        if 'this many simultaneous violations means the window itself is wrong' in warning:
            warnings[i]=warning.split(' — ',1)[0]+'. Review shared parameters and structural/preprocessing assumptions; warning count alone does not identify a faulty window.'
    for note in audit.get('notes',[]):
        warning='Model/uncertainty limitation: '+note
        if warning not in warnings: warnings.append(warning)
    if v.get('verdict')=='reject':
        v['recommended_action']='retry'
        v['retry_hints']=[
            'Review the reported hard failures and parameter_budget. A new supported k/R window must keep N_ind strictly above the actual parameter count; changing kweight does not increase N_ind.',
            'R bounds control the Fourier fit region; contribution-based path selection is not a geometric Reff cutoff. Do not shrink rmax merely to remove a high-sigma2 path.',
            'Check data-column/normalization choices and physically justified kweight/rbkg/windows. Large disorder, amplitude or E0 deviations can indicate model or preprocessing problems; low R-factor alone does not resolve them.',
            'No automatic foil calibration or invented S0^2. If the fixed structural/disorder model requires manual revision, stop and report the limitation rather than force a passing fit.']
        v['retry_hints'].append('Use failure_diagnostics to distinguish input/profile, nearest-sphere and outer-path failures. A gate rejection does not identify its cause. If additional host information is required, explicitly stop with that limitation.')
        v['instruction']='Do not report rejected fit values as accepted measurements. Use scientifically justified corrections within the fit budget, otherwise explicitly report failure.'
    elif warnings or v.get('verdict')=='caveat':
        v['verdict']='caveat';v['recommended_action']='report_with_caveats'
        v['instruction']='Report with every soft warning and model/uncertainty limitation. Missing uncertainty is not zero and boundary-limited errors are not reliable symmetric confidence intervals.'
    if not v['quantity_eligibility']['all_supported']:
        v['instruction']+=' Read quantity_eligibility per requested quantity: unsupported quantities are unresolved for quantitative use; descriptive/proxy values must retain their limitations and cannot be presented as supported measurements.'
    return v
