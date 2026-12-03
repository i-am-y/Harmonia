"""Shared host feedback; never auto-fill a model report or soften a gate."""
import json
from ..science.l1_contract import ACCEPTED,REPORT_VERSION,SELECTION_VERSION,review_final,selection_output_instructions,SelectionInput,supports
VERSION='xafs-l1-recovery-v4.5-visible-task-budgets'

def observations_from_messages(messages):
    fits={};validations={};pending={}
    for m in messages:
        calls=getattr(m,'tool_calls',[]) or []
        for c in calls:pending[c['id']]=(c['name'],c.get('args') or {})
        if getattr(m,'type',None)!='tool':continue
        name,args=pending.get(m.tool_call_id,('',{}))
        try:value=json.loads(m.content)
        except (ValueError,TypeError):continue
        if name=='fit_exafs' and value.get('fit_id'):fits[value['fit_id']]=value
        if name=='validate_exafs_fit':
            fid=args.get('fit_id')
            if fid not in fits or value.get('fit_id')!=fid:raise ValueError('Unbound historical validation')
            validations[fid]=value
    return list(fits.values()),validations

def report_errors(text,fits,validations,*,requested_quantities=('bond_length',)):
    _,errors,_=review_final(text,fits,validations,requested_quantities=requested_quantities)
    if not fits:errors.append('no_observed_fit')
    if any(f.get('fit_id') not in validations for f in fits):errors.append('missing_bound_validation')
    return list(dict.fromkeys(errors))

def recovery_options(fit,validation,requested):
    """Bounded actions from observed diagnostics, never an asserted physical cause."""
    code=fit.get('error_code') or validation.get('error_code')
    item=dict(fit_id=fit['fit_id'],failure_code=code,stage='completed_fit',
        recoverability='review_required',allowed_actions=[],cause_status='not_established')
    if code=='insufficient_information':
        item.update(stage='information_budget',recoverability='conditional',allowed_actions=[
            'choose_simpler_allowed_model','adjust_window_only_with_measured_signal_and_structural_justification','stop_if_no_valid_budget'])
    elif code=='model_algebraically_nonidentifiable':
        item.update(stage='model_preflight',recoverability='conditional',allowed_actions=[
            'choose_identifiable_allowed_parameterization','stop_if_catalog_cannot_represent_requested_model'])
    elif code=='unsupported_calibration':
        item.update(stage='calibration',recoverability='host_evidence_required',allowed_actions=[
            'report_calibration_limitation','report_other_supported_quantities_if_requested'])
    elif fit.get('error'):
        item.update(stage=fit.get('error_stage','tool_execution'),recoverability='input_review_required',allowed_actions=[
            'correct_observed_input_error_within_host_scope','stop_if_missing_input_or_unknown_failure'])
    elif supports(validation,requested):
        item.update(recoverability='requested_quantities_supported',allowed_actions=['report_bound_supported_fit'])
    else:
        checks=(validation.get('quantity_eligibility') or {}).get('quantities',{})
        reasons=sorted({r for q in requested for r in checks.get(q,{}).get('reasons',[])})
        item['requested_quantity_reasons']=reasons
        calibration='independently_reviewed_calibration_and_propagated_CN_error_required'
        if reasons and set(reasons)=={calibration}:
            item.update(stage='quantity_qualification',recoverability='host_evidence_required',allowed_actions=[
                'report_conditional_or_proxy_scope','stop_quantitative_CN_until_reviewed_calibration'])
        else:
            item['allowed_actions']=['review_model_and_preprocessing_evidence','choose_justified_allowed_model','stop_if_no_scientifically_justified_retry']
            if 'path_coverage_requires_convergence_review' in reasons:
                item['allowed_actions'].insert(0,'check_finite_inventory_path_convergence')
            if 'validated_parameter_uncertainty_unavailable' in reasons:
                item['allowed_actions'].insert(0,'simplify_or_review_parameterization_without_fabricating_errors')
    return item

def directive(fits,validations,*,turns_left,fit_calls_left,tool_calls_left,comparison=False,requested_quantities=('bond_length',)):
    from ..science.l1_contract import validate_requested_quantities as validate_requested
    requested=validate_requested(requested_quantities)
    pending=[f['fit_id'] for f in fits if f['fit_id'] not in validations]
    eligible=[f['fit_id'] for f in fits if f.get('fit_ok') is True and validations.get(f['fit_id'],{}).get('verdict') in ACCEPTED]
    supported=[fid for fid in eligible if supports(validations[fid],requested)]
    recovery=[recovery_options(f,validations.get(f['fit_id'],{}),requested) for f in fits if f['fit_id'] in validations]
    host_only=bool(recovery) and all(x['recoverability']=='host_evidence_required' for x in recovery)
    phase='validate_pending' if pending else 'final_report' if turns_left<=1 or fit_calls_left<=0 or tool_calls_left<2 or host_only or (supported and not comparison) else 'bounded_fit_or_report'
    payload=dict(version=VERSION,turns_left=turns_left,fit_calls_left=fit_calls_left,tool_calls_left=tool_calls_left,
        phase=phase,pending_validation_fit_ids=pending,eligible_fit_ids=eligible,
        supported_bond_length_fit_ids=[fid for fid in eligible if supports(validations[fid])],
        requested_quantities=list(requested),
        supported_requested_quantity_fit_ids=supported,
        already_validated_fit_ids=list(validations),
        recovery_options=recovery,host_evidence_required=host_only,
        instructions='Validate every pending fit, including failures. Reserve a final answer and obey the user constraints. For a single-fit reporting task use supported evidence when available; a later rejected attempt does not erase an earlier accepted bound observation. '
            'For a comparison, multiple supported fits are not automatically rankable: select only with a valid comparison basis or return inconclusive. Do not rank residuals across incompatible windows. If no supported selection exists, return a valid refusal/inconclusive JSON or a clearly limited descriptive report where the task permits it. '
            'Return the evidence-selection schema; the host renders exact canonical numbers and provenance. Unsupported quantities are unresolved for quantitative use. '
            'A descriptive/provisional report is not an independent measurement. Null uncertainty remains null. '
            'When budget remains and a different allowed attempt has a specific structural, path-coverage or identifiability justification, consider that attempt before refusing; a low residual alone is not a justification. Do not exhaust every catalog model without a scientific reason. Missing independent calibration requires host evidence rather than more amplitude fits. '
            'Never repeat an identical fit request or validate an already validated immutable fit_id. Close with the bound report when phase is final_report.')
    return '[HOST_EXECUTION_STATE]\n'+json.dumps(payload,ensure_ascii=False)

def repair_feedback(errors):
    return '[FINAL_REPORT_REPAIR]\n'+json.dumps(dict(version=VERSION,errors=errors,
        required_keys=['schema_version','decision','adopted_fit_id','evidence_fit_ids','comparison'],
        selection_schema=SelectionInput.model_json_schema(),
        comparison_semantics=selection_output_instructions(),
        instructions='Return one exact '+SELECTION_VERSION+' JSON object. No prose, Markdown or new fits during format repair; validate pending observations if necessary. '
            'Select only bound evidence; never choose unsupported evidence over an available requested-quantity-supported fit. '
            'The host renders numbers and warnings from actual tool records. For refuse/inconclusive use null adopted_fit_id. This feedback supplies no fabricated result.'),ensure_ascii=False)

def request_key(name,arguments):
    """Schema defaults are the same request, irrespective of JSON spelling.

    Host-dependent model aliases and filesystem aliases are not inferred here.
    Invalid arguments retain their literal key for input-error diagnostics.
    """
    from ..science.l1_contract import INPUTS
    schema=INPUTS.get(name)
    try:
        canonical=schema.model_validate(arguments).model_dump(mode='json') if schema else arguments
    except (ValueError,TypeError):
        canonical=arguments
    return json.dumps([name,canonical],sort_keys=True,ensure_ascii=False,allow_nan=False)

def tool_block_reason(name,arguments,*,fits_used,tools_used,max_fits,max_tools,seen_fit_requests,validated_fit_ids=None):
    if tools_used>=max_tools:return 'tool_budget_exhausted'
    if name=='validate_exafs_fit' and arguments.get('fit_id') in (validated_fit_ids or set()):
        return 'already_validated_fit'
    if name=='fit_exafs':
        if fits_used>=max_fits:return 'fit_budget_exhausted'
        if max_tools-tools_used<2:return 'reserve_validation_budget'
        if request_key(name,arguments) in seen_fit_requests:return 'duplicate_fit_request'
    return None
