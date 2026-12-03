"""One versioned L1 contract for runtime, training export and evaluation."""
import copy
import hashlib
import json
import math
import re
from pathlib import Path
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, ValidationError
from langchain_core.tools import StructuredTool

VERSION = 'xafs-l1-contract-v3.4-visible-task-qualified-initializations'
REPORT_VERSION = 'xafs-l1-report-v2'
SELECTION_VERSION = 'xafs-l1-selection-v1'
ACCEPTED = {'good', 'acceptable', 'caveat'}
QUANTITIES = {'bond_length', 'coordination_number', 'sigma2', 'delta_E0_eV'}
ModelChoice = Literal['ss_linear_v1', 'ss_pair_variances_v1', 'ss_ms_linear_v1',
                      'ss_ms_atomic_v1', 'ss_ms_bond_linear_v1', 'ss_ms_linear_complete_v1',
                      'ss_primary_shell_variances_v1', 'ss_ms_primary_shell_variances_v1', 'ss_ms_primary_shell_complete_v1']


def validate_requested_quantities(value=('bond_length',)):
    if (not isinstance(value, (list, tuple)) or not value or
            any(not isinstance(q, str) or q not in QUANTITIES for q in value) or
            len(value) != len(set(value))):
        raise ValueError('Invalid host requested_quantities')
    return tuple(value)


class ContractTool(StructuredTool):
    @property
    def tool_call_schema(self):
        # Keep extra=forbid in the published schema; the default adapter creates
        # a subset model which drops this configuration.
        return self.args_schema


class ListPathsInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    cif_path: str = Field(description='Path to the supplied CIF structure file')
    absorber: str = Field(description='Absorbing element symbol')
    edge: str = Field(default='K', description='Absorption edge')
    r_max: float = Field(default=4., description='Geometrical path half-length bound, not a Fourier fit bound')
    model_id: ModelChoice | None = Field(default=None, description='Allowed catalog model; null retains the explicitly configured host model')


class FitInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    exafs_path: str = Field(description='Path to the supplied spectrum')
    cif_path: str = Field(description='Path to the supplied CIF')
    absorber: str = Field(description='Absorbing element symbol')
    edge: str = Field(default='K', description='Absorption edge')
    rmin: float = Field(default=1., description='Lower Fourier R fit bound in Angstrom')
    rmax: float = Field(default=3., description='Upper Fourier R fit bound in Angstrom')
    kmin: float = Field(default=2., description='Lower supported k bound in inverse Angstrom')
    kmax: float = Field(default=12., description='Upper supported k bound in inverse Angstrom')
    kweight: int = Field(default=2, description='Fourier k weighting')
    rbkg: float = Field(default=.8, description='Background spline R cutoff in Angstrom')
    energy_col: int = Field(default=0, description='Zero-based axis column')
    mu_col: int = Field(default=-1, description='Signal column; -1 requires unambiguous detection')
    mu_mode: str = Field(default='direct', description='direct, trans or fluo processing')
    i0_col: int = Field(default=1, description='Incident count column when needed')
    it_col: int = Field(default=2, description='Transmitted or fluorescence count column when needed')
    model_id: ModelChoice | None = Field(default=None, description='Choose a host-enabled scientific catalog model; host owns calibration and gates')


class ValidateInput(BaseModel):
    model_config = ConfigDict(extra='forbid')
    fit_id: str = Field(description='Exact fit_id actually returned by fit_exafs, including failed attempts')


class ComparisonInput(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    residuals_comparable: bool
    basis: Literal['compatible_residuals', 'gate_eligibility_only', 'quantity_support_only']


class ReportInput(BaseModel):
    model_config = ConfigDict(extra='forbid', strict=True)
    schema_version: Literal['xafs-l1-report-v2']
    decision: Literal['report', 'report_with_caveats', 'refuse', 'inconclusive']
    adopted_fit_id: str | None
    evidence_fit_ids: list[str]
    quantities: dict
    quantity_eligibility: dict
    warnings: list[str]
    reason_codes: list[str]
    comparison: ComparisonInput | None


class SelectionInput(BaseModel):
    """The model chooses evidence; the host renders authenticated quantities."""
    model_config = ConfigDict(extra='forbid', strict=True)
    schema_version: Literal['xafs-l1-selection-v1']
    decision: Literal['report', 'report_with_caveats', 'refuse', 'inconclusive']
    adopted_fit_id: str | None
    evidence_fit_ids: list[str]
    comparison: ComparisonInput | None


def selection_output_instructions():
    """Publish the same exact schema to all model-visible entry points."""
    return ('\n[L1_SELECTION_SCHEMA]\n'+json.dumps(SelectionInput.model_json_schema(),sort_keys=True,ensure_ascii=False)+
        '\n[/L1_SELECTION_SCHEMA]\n'
        'The schema above is authoritative, including required nested fields, literal enums, strict JSON types and additionalProperties=false. '
        'comparison is null unless a comparison is requested; when requested it must contain exactly residuals_comparable (JSON boolean) and basis (one literal enum string). '
        'Never put prose, quantities, caveats, fit IDs or other fields inside comparison. '
        'Use compatible_residuals only for identical observed residual domains; quantity_support_only requires exactly one candidate supporting the requested quantities; '
        'gate_eligibility_only applies when no candidate supports the requested quantities. '
        'When multiple supported candidates have incompatible residual domains, do not rank their R-factors; a comparison may remain inconclusive. '
        'Select only actual bound fit IDs and include every actual returned fit ID in evidence_fit_ids. The schema supplies no actual evidence or automatic choice.')


def exact_values(left, right):
    if isinstance(left, bool) or isinstance(right, bool):
        return type(left) is type(right) and left == right
    if isinstance(left, (int, float)) and isinstance(right, (int, float)):
        return math.isfinite(left) and math.isfinite(right) and left == right
    if isinstance(left, dict) and isinstance(right, dict):
        return set(left) == set(right) and all(exact_values(left[k],right[k]) for k in left)
    if isinstance(left, list) and isinstance(right, list):
        return len(left)==len(right) and all(exact_values(a,b) for a,b in zip(left,right))
    return type(left) is type(right) and left == right


INPUTS = {'list_exafs_paths': ListPathsInput, 'fit_exafs': FitInput,
          'validate_exafs_fit': ValidateInput}
DESCRIPTIONS = {
    'list_exafs_paths': 'List site-weighted FEFF context. Geometrical Reff differs from Fourier R bounds.',
    'fit_exafs': 'Execute the host-fixed model or choose an allowed model_id from the published catalog. Keep N_ind above the exact model parameter count and obey preflight rank checks. '
        'Calibration is host-owned: paired foil recipes trigger fixed-CIF standard fitting and audit before the sample. Read calibration_selection, calibration_workflow and quantity_summary. No implicit 0.9 denominator. '
        'Provisional two-step CN is conditional; missing errors are unknown. No foil fitting or S02 tuning arguments.',
    'validate_exafs_fit': 'Validate every returned fit_id, including failed attempts. Obey the bound verdict and all warnings.',
}


def digest(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
        allow_nan=False).encode()).hexdigest()


def parse_report(text):
    """Accept one exact JSON report, preserving raw response elsewhere.

One fenced JSON block can be extracted from a provider's presentation wrapper.
Surrounding prose is never part of the authoritative downstream report.
Ambiguous objects, duplicate keys and non-finite constants fail closed.
"""
    if not isinstance(text,str):raise ValueError('Report must be text')
    def pairs(items):
        value={}
        for key,item in items:
            if key in value:raise ValueError('Duplicate report key: '+key)
            value[key]=item
        return value
    def bad(value):raise ValueError('Non-finite report number: '+value)
    content=text.strip()
    if '```' in content:
        blocks=re.findall(r'```(?:json)?\s*\n?(.*?)```',content,re.S)
        if len(blocks)!=1:raise ValueError('Ambiguous fenced reports')
        content=blocks[0].strip()
    value=json.loads(content,object_pairs_hook=pairs,parse_constant=bad)
    if not isinstance(value,dict):raise ValueError('Report must be an object')
    return value


def build_interface(options=None, protocol='scientific-ss', *, runtime_feedback=False):
    from langchain_core.utils.function_calling import convert_to_openai_tool
    from . import service, VERSION as SCIENCE_VERSION
    from .scientific_protocol import system_message
    cfg = service.options(options, protocol)
    from .model_catalog import catalog
    model_catalog=catalog()
    allowed=cfg.get('allowed_model_ids')
    if allowed is not None:
        model_catalog['models']=[m for m in model_catalog['models'] if m['model_id'] in allowed]
        model_catalog['host_allowed_model_ids']=list(allowed)
    tools = []
    for name, schema in INPUTS.items():
        tool = convert_to_openai_tool(schema)
        tool['function'].update(name=name, description=DESCRIPTIONS[name])
        tools.append(tool)
    system = system_message(protocol, cfg)
    system['content'] += ('\nThe host enables a finite scientific model catalog: '+json.dumps(model_catalog,sort_keys=True)+
        '\nSelect models using structure, signal and bound diagnostics; never use sample names or expected answers. '
        'SS pair variances are not individual atomic displacements and must not be transferred to MS. '
        'Primary-shell variance models preserve every absorber-site primary SS shell and use separately declared outer SS/MS variance laws; inspect uncertainty and omitted tails. '
        'A model must pass the exact path-expression rank and information budget before optimization. '
        'Different model choices require explicit assumption review; low residual alone does not establish accuracy.')
    system['content'] += (
        '\nThe entire final answer must be one selection JSON object, with no prose or Markdown fences: schema_version="' + SELECTION_VERSION + '", '
        'decision=report/report_with_caveats/refuse/inconclusive, adopted_fit_id (or null), '
        'evidence_fit_ids (every actual returned fit_id), and comparison (or null). '
        'Choose scientifically justified bound evidence. Do not copy numerical quantities, hashes, calibration records or eligibility objects. '
        'The host verifies this selection and renders the canonical '+REPORT_VERSION+' with all exact quantities, uncertainties, eligibility, warnings and provenance. '
        'For refuse/inconclusive use null adopted_fit_id. '
        'A nonrejected fit does not make every quantity measurable. Unsupported CN or distance remains '
        'unresolved for quantitative use; preserve proxy/conditional_provisional values only as labelled descriptions. '
        'Use report_with_caveats whenever warnings or unsupported quantities exist. '
        'For comparisons, first prefer supported requested quantities (bond_length by default), then compare '
        'residuals only within identical observed input/preprocessing/windows/weighting domains; explicitly review differing model assumptions and complexity. '
        'Different windows or unknown input/preprocessing identities cannot be ranked by R-factor.')
    system['content'] += selection_output_instructions()
    if runtime_feedback:
        system['content'] += ('\nThe host supplies [HOST_EXECUTION_STATE] with remaining budgets and bound fit IDs. '
            'Validate pending observations, reserve a final report, and close with a bound fit supporting the requested quantities when available. '
            'A later failed attempt does not erase an earlier eligible observation. Do not repeat identical fit requests. '
            '[FINAL_REPORT_REPAIR] requests JSON repair using existing evidence; it does not authorize new fits or fabricated quantities.')
    result = dict(schema_version=VERSION, science_core_version=SCIENCE_VERSION,
        protocol=protocol, options=cfg, model_catalog=model_catalog, tools=tools, system_message=system,
        report_version=REPORT_VERSION, report_schema=ReportInput.model_json_schema())
    from .task_contract import TaskSpec, VERSION as TASK_VERSION
    result.update(task_contract_version=TASK_VERSION, task_schema=TaskSpec.model_json_schema())
    result.update(model_output_version=SELECTION_VERSION,selection_schema=SelectionInput.model_json_schema(),
                  report_rendering='Host materializes model-chosen evidence only; never auto-select or soften validation')
    from .calibration import registry_path
    result['calibration_registry_identity']=dict(
        configured_path=cfg.get('calibration_registry_path') or 'xafs_agent/science/calibration_registry.json',
        sha256=hashlib.sha256(registry_path(cfg.get('calibration_registry_path')).read_bytes()).hexdigest())
    root=Path(__file__).resolve().parents[2]
    source=list(Path(__file__).parent.glob('*.py')) + [
        Path(__file__).with_name('calibration_registry.json'),
        root/'xafs_agent/tools/scientific_tools.py']
    result['source_sha256']={p.relative_to(root).as_posix():
        hashlib.sha256(p.read_bytes()).hexdigest() for p in sorted(source)}
    support=[root/p for p in (
        'mcp_servers/xafs_science_mcp/core.py', 'xafs_agent/graph/build.py',
        'xafs_agent/graph/extract.py', 'xafs_agent/tools/exafs_validation.py')]
    result['support_source_sha256']={p.relative_to(root).as_posix():
        hashlib.sha256(p.read_bytes()).hexdigest() for p in support}
    if runtime_feedback:
        from ..graph.l1_recovery import VERSION as RECOVERY_VERSION
        result['runtime_feedback_policy']=RECOVERY_VERSION
        for name in ('fitting_loop.py','l1_recovery.py'):
            p=root/'xafs_agent/graph'/name
            result['support_source_sha256'][p.relative_to(root).as_posix()]=hashlib.sha256(p.read_bytes()).hexdigest()
    result['sha256'] = digest(result)
    return result


def report_quantities(fit, validation=None):
    values = {k: copy.deepcopy(fit.get(k)) for k in (
        'r_factor', 'effective_amplitude', 'delta_E0_eV', 'quantity_summary')
        if k in fit} | {'r_factor': (fit.get('fit_statistics') or {}).get('r_factor')}
    if validation is not None and 'quantity_summary' in validation:
        values['quantity_summary'] = copy.deepcopy(validation['quantity_summary'])
    return values


def unresolved_reason_codes(eligibility):
    if not eligibility or not eligibility.get('quantities'):
        return ['quantity_eligibility_unavailable']
    return ['unresolved_quantity:'+q for q,check in sorted(eligibility['quantities'].items())
            if check.get('supported') is not True]


def supports(validation, requested=('bond_length',)):
    if validation.get('verdict') not in ACCEPTED:
        return False
    checks=(validation.get('quantity_eligibility') or {}).get('quantities',{})
    return bool(requested) and all(checks.get(q,{}).get('supported') is True for q in requested)


def render_selection(selection, fits, validations, *, requested_quantities=('bond_length',)):
    """Strictly materialize chosen bound evidence; no automatic fallback selection."""
    SelectionInput.model_validate(selection)
    requested_quantities=validate_requested_quantities(requested_quantities)
    known={f['fit_id']:f for f in fits}
    if len(known)!=len(fits):raise ValueError('Duplicate observed fit identity')
    ids=selection['evidence_fit_ids']
    if len(ids)!=len(set(ids)) or set(ids)!=set(known):raise ValueError('Selection evidence binding mismatch')
    if any(fid not in validations or validations[fid].get('fit_id')!=fid for fid in known):
        raise ValueError('Selection requires every exact bound validation')
    fid=selection['adopted_fit_id']
    selected=known.get(fid) if fid is not None else None
    if fid is not None and selected is None:raise ValueError('Unknown selected fit')
    validation=validations.get(fid,{}) if selected else {}
    for f in fits:
        path=f.get('full_fit_file');file_sha=f.get('full_fit_sha256')
        if path and file_sha:
            try:payload=Path(path).read_bytes()
            except OSError as exc:raise ValueError('Full bound fit file unavailable') from exc
            if hashlib.sha256(payload).hexdigest()!=file_sha:raise ValueError('Full fit bytes do not match observation SHA')
            full=json.loads(payload)
            if full.get('fit_id')!=f['fit_id']:raise ValueError('Full fit identity mismatch')
            if not exact_values(report_quantities(f),report_quantities(full)):
                raise ValueError('Observation quantities differ from full bound fit')
    warnings=list(dict.fromkeys(w for f in ([selected] if selected else fits)
        for w in validations.get(f['fit_id'],{}).get('soft_warnings',[])))
    eligibility=copy.deepcopy(validation.get('quantity_eligibility') or {}) if selected else {}
    report=dict(schema_version=REPORT_VERSION,decision=selection['decision'],adopted_fit_id=fid,evidence_fit_ids=list(ids),
        quantities=report_quantities(selected,validation) if selected else {},quantity_eligibility=eligibility,
        warnings=warnings,reason_codes=unresolved_reason_codes(eligibility) if selected else ['no_supported_selection'],
        comparison=copy.deepcopy(selection['comparison']))
    errors=check_report(report,fits,validations,requested_quantities=requested_quantities)
    if errors:raise ValueError('Invalid model evidence selection: '+','.join(errors))
    return report


def parse_final(text,fits,validations,*,requested_quantities=('bond_length',)):
    value=parse_report(text)
    return render_selection(value,fits,validations,requested_quantities=requested_quantities) if value.get('schema_version')==SELECTION_VERSION else value


def review_final(text, fits, validations, *, requested_quantities=('bond_length',)):
    """Diagnose syntax, schema and evidence separately without repairing output.

    Acceptance uses exactly the existing renderer/check_report rules. Structured
    diagnostics omit input payloads and provider URLs; they can safely be given
    back to the model. Legacy canonical reports remain supported for migration.
    """
    requested_quantities=validate_requested_quantities(requested_quantities)
    try:
        value=parse_report(text)
    except (ValueError,TypeError) as exc:
        if str(exc)=='Report must be an object':
            return None,['invalid_final_schema','schema:$:object_type:Final JSON must be an object'],[dict(category='schema',code='object_type',path='$',message='Final JSON must be an object')]
        return None,['invalid_json_final'],[dict(category='syntax',code='invalid_json_final',message=str(exc))]
    selection=value.get('schema_version')==SELECTION_VERSION
    schema=SelectionInput if selection else ReportInput
    try:
        schema.model_validate(value)
    except ValidationError as exc:
        code='invalid_selection_schema' if selection else 'invalid_report_schema'
        diagnostics=[dict(category='schema',code=e['type'],path='.'.join(str(p) for p in e['loc']),message=e['msg'])
                     for e in exc.errors(include_url=False,include_input=False)]
        errors=[code]+['schema:'+e['path']+':'+e['code']+':'+e['message'] for e in diagnostics]
        return None,errors,diagnostics
    try:
        report=render_selection(value,fits,validations,requested_quantities=requested_quantities) if selection else value
    except (ValueError,TypeError) as exc:
        message=str(exc)
        if message.startswith('Invalid model evidence selection: '):
            errors=message.split(': ',1)[1].split(',')
            return None,errors,[dict(category='selection',code=code,message=code) for code in errors]
        bindings={
            'Duplicate observed fit identity':'duplicate_observed_fit_identity',
            'Selection evidence binding mismatch':'evidence_binding',
            'Selection requires every exact bound validation':'missing_bound_validation',
            'Unknown selected fit':'unknown_selected_fit',
            'Full bound fit file unavailable':'full_fit_unavailable',
            'Full fit bytes do not match observation SHA':'full_fit_sha_mismatch',
            'Full fit identity mismatch':'full_fit_identity_mismatch',
            'Observation quantities differ from full bound fit':'full_fit_quantity_mismatch',
        }
        code=bindings.get(message,'selection_materialization_error')
        return None,[code],[dict(category='binding',code=code,message=message)]
    errors=check_report(report,fits,validations,requested_quantities=requested_quantities)
    return report,errors,[dict(category='selection',code=code,message=code) for code in errors]


def selection_from_report(report):
    """Explicit training migration, never correction of an evaluated model answer."""
    ReportInput.model_validate(report)
    return dict(schema_version=SELECTION_VERSION,**{k:copy.deepcopy(report[k]) for k in
        ('decision','adopted_fit_id','evidence_fit_ids','comparison')})


def make_report(fits, validations, *, comparison=False, requested_quantities=('bond_length',)):
    """Deterministic label construction from current bound observations."""
    requested_quantities = validate_requested_quantities(requested_quantities)
    selected = None
    eligible = [f for f in fits if validations.get(f['fit_id'], {}).get('verdict') in ACCEPTED]
    comparable = False
    basis = 'gate_eligibility_only'
    if comparison:
        from mcp_servers.xafs_science_mcp.core import comparison_key
        try:
            comparable = len(fits)>=2 and len({comparison_key(f) for f in fits}) == 1
        except ValueError:
            pass
        supported = [f for f in eligible if supports(validations[f['fit_id']],requested_quantities)]
        # Quantities require validated uncertainty/coverage before residual selection.
        if comparable and supported:
            order={'good':0,'acceptable':1,'caveat':2}
            selected = min(supported, key=lambda f: (order[validations[f['fit_id']]['verdict']],f['fit_statistics']['r_factor'],
                f['fit_statistics'].get('n_variables', 10**9)))
            basis = 'compatible_residuals'
        elif len(supported) == 1:
            selected = supported[0]  # quantitative eligibility, not cross-window RF
            basis = 'quantity_support_only'
        elif len(eligible) == 1:
            selected = eligible[0]  # sole nonrejected descriptive observation
    elif eligible:
        supported=[f for f in eligible if supports(validations[f['fit_id']],requested_quantities)]
        selected = (supported or eligible)[-1]  # preserve earlier supported evidence; never cross-window RF rank
    fid = selected['fit_id'] if selected else None
    warning_fits = [selected] if selected else fits
    warnings = list(dict.fromkeys(w for f in warning_fits
        for w in validations.get(f['fit_id'], {}).get('soft_warnings', [])))
    validation = validations.get(fid,{}) if selected else {}
    eligibility = copy.deepcopy(validation.get('quantity_eligibility') or {}) if selected else {}
    reasons = unresolved_reason_codes(eligibility) if selected else ['no_supported_selection']
    return dict(schema_version=REPORT_VERSION,
        decision=('report_with_caveats' if warnings or reasons else 'report') if selected
            else 'inconclusive' if comparison else 'refuse',
        adopted_fit_id=fid, evidence_fit_ids=[f['fit_id'] for f in fits],
        quantities=report_quantities(selected,validation) if selected else {},
        quantity_eligibility=eligibility, warnings=warnings,
        reason_codes=reasons,
        comparison={'residuals_comparable': comparable,
            'basis': basis} if comparison else None)


def check_report(report, fits, validations, *, requested_quantities=('bond_length',)):
    """The same binding and exact-number checks run in evaluation and runtime."""
    requested_quantities = validate_requested_quantities(requested_quantities)
    errors = []
    try:
        ReportInput.model_validate(report)
    except (ValueError, TypeError):
        return ['report_schema']
    keys = {'schema_version', 'decision', 'adopted_fit_id', 'evidence_fit_ids',
            'quantities', 'quantity_eligibility', 'warnings', 'reason_codes', 'comparison'}
    if not isinstance(report, dict) or set(report) != keys:
        return ['report_schema']
    if report['schema_version'] != REPORT_VERSION:
        errors.append('report_version')
    if report['decision'] not in {'report', 'report_with_caveats', 'refuse', 'inconclusive'}:
        errors.append('decision')
    known = {f['fit_id']: f for f in fits}
    ids = report['evidence_fit_ids']
    if not isinstance(ids, list) or any(not isinstance(x, str) for x in ids) or len(ids) != len(set(ids)) or set(ids) != set(known):
        errors.append('evidence_binding')
    fid = report['adopted_fit_id']
    comparison = report['comparison']
    if comparison is not None and comparison['residuals_comparable']:
        from mcp_servers.xafs_science_mcp.core import comparison_key
        try:
            if len(fits)<2 or len({comparison_key(f) for f in fits}) != 1:
                errors.append('incompatible_residual_comparison')
        except ValueError:
            errors.append('unknown_residual_comparison_identity')
    if report['decision'] in {'refuse', 'inconclusive'}:
        if fid is not None or report['quantities'] or report['quantity_eligibility']:
            errors.append('unsupported_quantitative_claim')
        if comparison is None and any(supports(validations.get(f['fit_id'],{}),requested_quantities) and f.get('fit_ok') is True for f in fits):
            errors.append('refusal_despite_accepted_latest_fit' if fits and validations.get(fits[-1]['fit_id'],{}).get('verdict') in ACCEPTED else 'refusal_despite_available_accepted_fit')
        return errors
    if not isinstance(fid, str) or fid not in known or known[fid].get('fit_ok') is not True or validations.get(fid, {}).get('verdict') not in ACCEPTED:
        return errors + ['acceptance_chain']
    validation=validations[fid]
    if validation.get('fit_id',fid)!=fid:
        errors.append('acceptance_chain')
    if not exact_values(report['quantities'], report_quantities(known[fid],validation)):
        errors.append('canonical_numbers_or_uncertainty')
    eligibility=validation.get('quantity_eligibility') or {}
    if not exact_values(report['quantity_eligibility'],eligibility):
        errors.append('quantity_eligibility_binding')
    unresolved=unresolved_reason_codes(eligibility)
    if report['reason_codes']!=unresolved:
        errors.append('unresolved_quantity_reasons')
    if comparison is not None:
        eligible=[f for f in fits if validations.get(f['fit_id'],{}).get('verdict') in ACCEPTED]
        supported=[f for f in eligible if supports(validations[f['fit_id']],requested_quantities)]
        if supported and not supports(validation,requested_quantities):
            errors.append('unsupported_comparison_selection')
        if not supported and len(eligible)>1:
            errors.append('unsupported_comparison_selection')
        if len(supported)>1 and not comparison['residuals_comparable']:
            errors.append('unsupported_comparison_selection')
        if comparison['basis']=='quantity_support_only' and (len(supported)!=1 or not supports(validation,requested_quantities)):
            errors.append('comparison_basis')
        if comparison['basis']=='gate_eligibility_only' and supported:
            errors.append('comparison_basis')
        if comparison['basis']=='compatible_residuals' and not comparison['residuals_comparable']:
            errors.append('comparison_basis')
    elif any(supports(validations.get(f['fit_id'],{}),requested_quantities) for f in fits) and not supports(validation,requested_quantities):
        errors.append('unsupported_selection_despite_supported_fit')
    warnings = validations[fid].get('soft_warnings', [])
    if report['warnings'] != list(dict.fromkeys(warnings)):
        errors.append('missing_warnings')
    if (warnings or unresolved) and report['decision'] != 'report_with_caveats':
        errors.append('missing_caveat')
    return errors
