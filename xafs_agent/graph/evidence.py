"""One canonical scientific record shared by all downstream experts.

Reference integrity is deterministic; whether prose is scientifically supported
still requires substantive review. LLM summaries never overwrite this record.
"""
import copy
import hashlib
import json
import math
import re
from typing import Literal

from pydantic import BaseModel, ConfigDict, Field, model_validator
from .quantity_catalog import build_quantity_catalog, VERSION as QUANTITY_CATALOG_VERSION
from .review_decisions import ReviewDecision
from .repairs import ItemValidationError

CHEMICAL_SYMBOLS = frozenset(('H He Li Be B C N O F Ne Na Mg Al Si P S Cl Ar K Ca Sc Ti V Cr Mn Fe Co Ni Cu Zn '
    'Ga Ge As Se Br Kr Rb Sr Y Zr Nb Mo Tc Ru Rh Pd Ag Cd In Sn Sb Te I Xe Cs Ba La Ce Pr Nd Pm '
    'Sm Eu Gd Tb Dy Ho Er Tm Yb Lu Hf Ta W Re Os Ir Pt Au Hg Tl Pb Bi Po At Rn Fr Ra Ac Th Pa '
    'U Np Pu Am Cm Bk Cf Es Fm Md No Lr Rf Db Sg Bh Hs Mt Ds Rg Cn Nh Fl Mc Lv Ts Og').split())

REPORT_VERSION = "xafs-downstream-report-v2"
SOURCE_EXCERPT_VERSION = 'xafs-source-excerpts-v1'
WARNING_REFERENCE_VERSION = 'xafs-warning-references-v1'


def warning_catalog(bundle):
    """Bind host-produced limitations to the selected fit, never to model prose."""
    catalog = {}
    for text in bundle.get('mandatory_warnings', []):
        if not isinstance(text, str) or not text.strip():
            continue
        binding = json.dumps([bundle.get('selected_fit_id'), text], ensure_ascii=False, separators=(',', ':'))
        key = 'warning_' + hashlib.sha256(binding.encode('utf-8')).hexdigest()[:24]
        catalog[key] = dict(text=text, evidence_id='fit:' + str(bundle.get('selected_fit_id')),
                            role='host_limitation', text_sha256=hashlib.sha256(text.encode('utf-8')).hexdigest())
    return catalog


def source_excerpt_catalog(items):
    """Immutable, short source spans; models select ids rather than retype numbers."""
    catalog = {}
    for eid,item in items.items():
        if item['kind'] not in {'context','literature'}:
            continue
        content=item.get('content','')
        for line in content.splitlines():
            remaining=line.strip()
            while remaining:
                end=min(500,len(remaining))
                if end<len(remaining):
                    boundary=max(remaining.rfind(' ',max(0,end-100),end),remaining.rfind('。',max(0,end-100),end))
                    if boundary>0:end=boundary+1
                    while end>0 and remaining[end-1] in '0123456789.' and remaining[end] in '0123456789.':end-=1
                    if not end:raise ValueError('Source contains an overlong numeric token')
                excerpt=remaining[:end].strip();remaining=remaining[end:].lstrip()
                if not excerpt:continue
                source_sha256=hashlib.sha256(content.encode()).hexdigest()
                identifier='excerpt_'+hashlib.sha256((eid+'\0'+source_sha256+'\0'+excerpt).encode()).hexdigest()[:24]
                catalog[identifier]=dict(evidence_id=eid,excerpt=excerpt,kind=item['kind'],
                    source_sha256=source_sha256)
    return catalog


def source_material_labels(content):
    """Complete source-spelled material names, never free quantities."""
    compound=r'(?:[A-Z][a-z]?\d{0,3}){1,8}'
    pattern=r'(?<![A-Za-z0-9_])'+compound+r'(?:[.·∙⋅][1-9]\d?H2O|\([-−]?\d{3}\))(?![A-Za-z0-9_])'
    labels=set()
    for match in re.finditer(pattern,content):
        label=match[0]
        if not all(s in CHEMICAL_SYMBOLS for s in re.findall(r'[A-Z][a-z]?',label)):
            continue
        labels.add(label)
        if re.search(r'[.·∙⋅][1-9]\d?H2O$',label):
            # The input names use an ASCII hydrate dot; prose may use its
            # conventional middle-dot spelling. No atom/count is changed.
            labels.add(re.sub(r'[.·∙⋅](?=[1-9]\d?H2O$)','·',label))
    # Charges, ligand counts and supported-material ratios are parts of an
    # exact source identity. They do not authorize an attached measurement.
    extended = [
        compound+r'(?:cys\d{1,3})?\^[1-9]\d?[+-]',
        compound+r'[1-8]?[+-]',
        compound+r'/'+compound+r'(?:-[xyz])?',
    ]
    for expression in extended:
        for match in re.finditer(r'(?<![A-Za-z0-9_])'+expression+r'(?![A-Za-z0-9_])',content):
            if all(s in CHEMICAL_SYMBOLS for s in re.findall(r'[A-Z][a-z]?',match[0])):
                labels.add(match[0])
    # Subscript typography preserves exactly the source's atoms and counts.
    # It is never a global conversion of report digits or measured values.
    canonical=content.translate(str.maketrans('₀₁₂₃₄₅₆₇₈₉','0123456789'))
    atom=r'[A-Z][a-z]?(?:[1-9]\d{0,3})?'
    formula=r'(?:'+atom+r'){1,8}(?:\((?:'+atom+r'){1,8}\)[1-9]\d{0,3}){0,4}'
    for match in re.finditer(r'(?<![A-Za-z0-9_])'+formula+r'(?![A-Za-z0-9_^+−-]|\.\d)',canonical):
        value=match[0];symbols=re.findall(r'[A-Z][a-z]?',value)
        if (len(symbols)<2 or not re.search(r'\d',value) or value.startswith(('CN','RF','S0'))
                or not all(s in CHEMICAL_SYMBOLS for s in symbols)):
            continue
        labels.add(value)
        labels.add(value.translate(str.maketrans('0123456789','₀₁₂₃₄₅₆₇₈₉')))
    # Mask complete identities before a shorter formula prefix such as
    # RuO2 inside the already-bound RuO2(110) surface name.
    return sorted(labels,key=lambda value:(-len(value),value))


def source_document_labels(content):
    """Literal source object names, never numerical values in those objects."""
    labels=re.findall(r'(?i)(?<![A-Za-z0-9_])(?:Supplementary\s+)?(?:Table|Fig(?:ure)?\.?|Shell)\s*S?\d+[a-z]?(?![A-Za-z0-9_])',content)
    # An exact supplied k-weight notation is a source analysis-setting name,
    # never a free fitted value or authority for a current-sample setting.
    labels+=re.findall(r'(?<![A-Za-z0-9_])k[123](?=\s*(?:加权|[- ]weighted\b|[- ]weighting\b))',content)
    return sorted(set(labels+source_material_labels(content)))


def _scrub_bound_window_settings(text,bundle):
    """Only named, unit-correct settings may be literal in qualitative reviews."""
    item=bundle['items'].get('fit:'+str(bundle.get('selected_fit_id')), {})
    native=item.get('content',{}) if item.get('kind')=='fitted' else {}
    # Ignore a mutable cached catalog; the selected native record is the source.
    catalog=build_quantity_catalog(native,item.get('verdict'))
    units={'angstrom':{'angstrom','angstroms','å','埃'},
           'angstrom^-1':{'angstrom^-1','å^-1','å⁻¹','å-1','å−1','埃^-1','埃⁻¹','埃-1','埃−1'}}
    def bind(match):
        axis=match['axis'].lower()
        index='1' if match['bound'].lower().startswith(('upper','上限')) else '0'
        field=axis+'_window.'+index;meta=catalog.get(field,{})
        number=float(match['number'])
        if (meta.get('role')!='fit_condition' or meta.get('quantity') is not None
                or not math.isfinite(number) or number!=meta.get('value')
                or match['unit'].casefold() not in units.get(meta.get('unit'),set())):
            raise ValueError('Named window setting differs from selected native field '+field+' or its unit; use the exact field name instead')
        return 'HOST_BOUND_WINDOW_SETTING'
    return re.sub(r'(?i)(?<![A-Za-z0-9_])(?P<axis>[kr])\s*(?:[_ -]?window|窗口)\s*'
        r'(?P<bound>upper(?:\s+bound)?|lower(?:\s+bound)?|上限|下限)\s*(?:is|为|是|=|:|：)?\s*'
        r'(?P<number>[-+]?(?:\d+(?:\.\d*)?|\.\d+)(?:[eE][-+]?\d+)?)\s*'
        r'(?P<unit>angstroms?(?:\^-1)?|Å(?:\^-1|⁻¹|−1|-1)?|埃(?:\^-1|⁻¹|−1|-1)?|eV)',bind,text)


def build_evidence(fit, verdict, context="", literature=""):
    items = {}
    if fit:
        scientific = {k: copy.deepcopy(fit[k]) for k in (
            "fit_id", "shells", "fit_statistics", "amplitude_S02", "amplitude_err",
            "multiple_scattering_paths", "scientific_model", "structure", "parameter_errors",
            "effective_amplitude", "s02_fixed", "s02_assumed", "amplitude_provenance", "input_provenance",
            "fit_protocol", "scientific_core_version",
            "s02_method", "foil_fit", "delta_E0_eV", "k_window", "r_window",
            "window_provenance", "parameter_budget", "quantity_summary",
            "calibration_selection", "calibration_applied", "calibration_workflow", "conditional_quotable_quantities",
            "model_config", "model_design", "model_review", "path_selection", "fit_inputs", "n_paths_fit", "kweight",
            "params", "parameter_covariance", "parameter_diagnostics", "uncertainty_notes", "uncertainty_warnings",
            "cn_calibration_covariance", "cn_calibration_covariance_shell_indices",
            "provenance", "quotable_quantities", "not_quotable_quantities", "validation") if k in fit}
        items["fit:" + str(fit.get("fit_id", "unidentified"))] = {
            "kind": "fitted", "content": scientific, "verdict": verdict}
    if context:
        items["context:sample"] = {"kind": "context", "content": context}
    chunks = re.split(r"\[Source:\s*([^\]]+)\]", literature)
    for i in range(1, len(chunks), 2):
        source, content = chunks[i], chunks[i + 1]
        key = "literature:" + hashlib.sha256((source + content).encode()).hexdigest()[:12]
        items[key] = {"kind": "literature", "source": source, "content": content,
                      "verified": False}
    warnings = list((fit or {}).get("uncertainty_warnings") or [])
    warnings += list(((fit or {}).get("validation") or {}).get("soft_warnings") or [])
    constraints = list(((fit or {}).get("model_config") or {}).get("limitations") or [])
    if any(s.get("sigma2_shared") for s in (fit or {}).get("shells", [])):
        constraints.append("Shared parameters are constraints, not independent evidence of equal disorder.")
    bundle = {"selected_fit_id": (fit or {}).get("fit_id"), "items": items,
            "report_contract": REPORT_VERSION, "quantity_catalog_version": QUANTITY_CATALOG_VERSION,
            "source_excerpt_contract": SOURCE_EXCERPT_VERSION,"source_excerpt_catalog":source_excerpt_catalog(items),
            "quantity_catalog": build_quantity_catalog(fit or {}, verdict),
            "mandatory_warnings": list(dict.fromkeys(warnings + constraints)),
            "units": {"bond_length_fit": "angstrom", "effective_path_length_fit": "angstrom",
                      "R_eff_crystal": "angstrom", "delta_R": "angstrom", "sigma2": "angstrom^2",
                      "delta_E0_eV": "eV", "del_e0": "eV", "dr": "angstrom",
                      "u_Cu": "angstrom^2",
                      "coordination_number": "dimensionless", "r_factor": "dimensionless",
                      "reduced_chi_square": "dimensionless", "n_independent": "dimensionless",
                      "n_independent_nyquist": "dimensionless", "n_variables": "dimensionless",
                      "nind_per_variable": "dimensionless", "resolution_limit_angstrom": "angstrom",
                      "crystal_degeneracy": "dimensionless", "unweighted_path_degeneracy": "dimensionless",
                      "effective_amplitude": "dimensionless", "amplitude_S02": "dimensionless",
                      "s02_fixed": "dimensionless", "s02_assumed": "dimensionless",
                      "amp": "dimensionless", "amplitude_err": "dimensionless", "delta_E0_err": "eV",
                      "delta_R_err": "angstrom", "bond_length_err": "angstrom",
                       "sigma2_err": "angstrom^2"}}
    bundle['warning_reference_contract'] = WARNING_REFERENCE_VERSION
    bundle['warning_catalog'] = warning_catalog(bundle)
    return bundle


def evidence_for(state, archive=False):
    # Rebuild from authoritative state on every read: a generated summary or
    # stale mutable evidence_bundle cannot change fit numbers or references.
    bundle = build_evidence(state.get("exafs_fit_data"), state.get("fit_verdict"),
                          state.get("material_context", ""),
                          state.get('kb_evidence_archive') or state.get("kb_evidence", ""))
    visible = (state.get('debate_state') or {}).get('visible_literature_ids')
    if not archive and visible is not None:
        bundle['items'] = {key:item for key,item in bundle['items'].items()
                           if item['kind'] != 'literature' or key in visible}
        bundle['source_excerpt_catalog'] = source_excerpt_catalog(bundle['items'])
    return bundle


def render_evidence(bundle):
    blocks = []
    eid = 'fit:' + str(bundle.get('selected_fit_id'))
    catalog = bundle.get('quantity_catalog', {})
    supported = None
    if eid in bundle['items']:
        supported = next((name for name, meta in catalog.items() if meta['quantity'] == 'bond_length'
            and meta['supported'] and meta['role'] not in {'standard_error', 'reference_structure'}), None)
        reference = next((name for name, meta in catalog.items() if meta['role'] == 'reference_structure'), None)
        for cid, field, scope, text, limits in [
            ('bound_distance', supported, 'supported', 'Conditional model distance {q0}', []),
            ('fixed_reference', reference, 'reference', 'Fixed CIF reference {q0}', ['Fixed CIF geometry, not a measured population.']),
        ]:
            if field:
                blocks.append(dict(claim_id=cid, text=text, level='fitted' if scope == 'supported' else 'inferred',
                    evidence_ids=[eid], limitations=limits, quantities=[dict(evidence_id=eid, field=field, scope=scope)]))
        if not any(meta['quantity'] == 'coordination_number' and meta['supported'] for meta in catalog.values()):
            blocks.append(dict(claim_id='cn_limitation', text='CN is not an independent measurement; independent calibration is unavailable.',
                level='inferred', evidence_ids=[eid], limitations=['Do not report the amplitude proxy as measured coordination.'], quantities=[]))
    literature = next(((key, item) for key, item in bundle['items'].items()
        if item['kind'] == 'literature' and item.get('content', '').strip()), None)
    if literature:
        key, item = literature
        excerpt_id=next(k for k,v in source_excerpt_catalog(bundle['items']).items() if v['evidence_id']==key)
        blocks.append(dict(claim_id='source_excerpt', text='Supplied reference passage {s0}', level='literature',
            evidence_ids=[key], limitations=['Source passage is not a current-sample measurement.'], quantities=[],
            source_quotes=[dict(evidence_id=key, excerpt_id=excerpt_id)]))
        if supported:
            blocks.append(dict(claim_id='fit_source_comparison',
                text='Conditional model distance {q0}; source-only passage {s0}. No numerical equivalence or current-sample identification is established by this comparison.',
                level='inferred',evidence_ids=[eid,key],
                limitations=['Model-conditional fit and separate source context; the source is not this sample or an independently verified calibration.'],
                quantities=[dict(evidence_id=eid,field=supported,scope='supported')],
                source_quotes=[dict(evidence_id=key,excerpt_id=excerpt_id)]))
    for block in blocks:
        _validate_claim_batch(Proposal(report='Building-block check', claims=[Claim.model_validate(block)], addressed_issue_ids=[]), bundle)
    displayed=copy.deepcopy(bundle)
    displayed['source_excerpt_catalog']=source_excerpt_catalog(bundle['items'])
    for item in displayed['items'].values():
        if item['kind'] in {'context','literature'}:
            item['content']='Verbatim source text is supplied in source_excerpt_catalog; preserve source grades and limitations.'
    return ("[AUTHORITATIVE EVIDENCE]\n" + json.dumps(displayed, ensure_ascii=False, allow_nan=False)
        + '\n[VALIDATED CLAIM BUILDING BLOCKS: copy only when relevant; preserve exact ids, grades and scopes]\n'
        + json.dumps(blocks, ensure_ascii=False, allow_nan=False))


class StrictRecord(BaseModel):
    model_config = ConfigDict(extra="forbid")


class Quantity(StrictRecord):
    evidence_id: str
    field: str
    # New models supply references only. Legacy value/unit assertions, when
    # present, still have to agree exactly; rendering always uses host values.
    value: float | None = Field(default=None, allow_inf_nan=False, strict=True)
    unit: str | None = None
    scope: Literal["supported", "diagnostic", "reference"] = "supported"


class SourceQuote(StrictRecord):
    evidence_id: str
    excerpt: str | None = Field(default=None,min_length=1,max_length=600)
    excerpt_id: str | None = Field(default=None,pattern=r'^excerpt_[a-f0-9]{24}$')

    @model_validator(mode='after')
    def one_source_selector(self):
        if (self.excerpt is None)==(self.excerpt_id is None):
            raise ValueError('Supply exactly one excerpt_id or legacy verbatim excerpt')
        return self


def source_quote_text(quote,bundle):
    source=bundle['items'].get(quote.evidence_id,{})
    if source.get('kind') not in {'context','literature'}:
        raise ValueError('Source quotation requires supplied context/literature evidence')
    if quote.excerpt_id is not None:
        entry=source_excerpt_catalog(bundle['items']).get(quote.excerpt_id)
        if not entry or entry['evidence_id']!=quote.evidence_id:
            raise ValueError('Unknown or mismatched source excerpt id; copy an id for this evidence source')
        return entry['excerpt']
    if quote.excerpt not in source.get('content',''):
        raise ValueError('source excerpt is not verbatim in the supplied evidence; choose excerpt_id from source_excerpt_catalog instead of transcribing')
    return quote.excerpt


class Claim(StrictRecord):
    claim_id: str = Field(pattern=r"^[A-Za-z][A-Za-z0-9_-]{0,63}$")
    text: str = Field(min_length=1)
    level: Literal["fitted", "context", "literature", "inferred", "beyond-EXAFS"]
    evidence_ids: list[str]
    limitations: list[str]
    quantities: list[Quantity] = Field(default_factory=list)
    source_quotes: list[SourceQuote] = Field(default_factory=list)
    warning_refs: list[str] = Field(default_factory=list)
    withdrawn: bool = False


class ReportSection(StrictRecord):
    heading: str = Field(min_length=1)
    claims: list[Claim] = Field(min_length=1)


class ScientificReport(StrictRecord):
    schema_version: Literal["xafs-downstream-report-v1", "xafs-downstream-report-v2"]
    sections: list[ReportSection] = Field(min_length=1)


class Proposal(StrictRecord):
    report: str = Field(min_length=1)
    claims: list[Claim] = Field(min_length=1)
    addressed_issue_ids: list[str]


class Issue(StrictRecord):
    issue_id: str = Field(min_length=1)
    claim_id: str
    severity: Literal["CRITICAL", "MAJOR", "MINOR"]
    description: str = Field(min_length=1)
    evidence_ids: list[str]
    status: Literal["open", "resolved"]
    claim_revision: int = 1
    gap_type: Literal['unspecified','literature','existing_evidence','sample_experiment',
                      'fit_qualification','wording'] = 'unspecified'
    needed_evidence: str = ''
    resolution_criterion: str = ''


class IssueUpdate(StrictRecord):
    issue_id: str
    claim_revision: int = Field(ge=1)
    status: Literal['open','resolved']
    description: str = Field(min_length=1)
    evidence_ids: list[str]


class Review(StrictRecord):
    report: str = Field(min_length=1)
    reviewed_claim_ids: list[str]
    issues: list[Issue]
    issue_updates: list[IssueUpdate] = Field(default_factory=list)


class DecisionReview(Review):
    # Legacy Review remains readable; every new native review uses this schema.
    decisions: list[ReviewDecision]


class Synthesis(StrictRecord):
    confirmed_claim_ids: list[str]
    amended_claim_ids: list[str]
    unresolved_issue_ids: list[str]


def _validate_claim_batch(proposal, bundle, identifiers=()):
    known = bundle["items"]
    ids = [c.claim_id for c in proposal.claims]
    names=[*ids,*proposal.addressed_issue_ids,*identifiers]
    audit_report_references(proposal.report, bundle, identifiers=names)
    if len(ids) != len(set(ids)):
        raise ValueError("duplicate claim ids")
    for claim in proposal.claims:
        if any(e not in known for e in claim.evidence_ids):
            raise ValueError("unknown evidence id")
        warnings = warning_catalog(bundle)
        for reference in claim.warning_refs:
            entry = warnings.get(reference)
            if entry is None or entry['evidence_id'] not in claim.evidence_ids:
                raise ValueError('Unknown or unbound warning reference ' + repr(reference) +
                                 '; copy warning_catalog ids belonging to this claim evidence')
        if claim.level in {"fitted", "context", "literature"} and not any(
                known[e]["kind"] == claim.level for e in claim.evidence_ids):
            raise ValueError("claim evidence grade does not match its sources")
        if claim.level == "inferred" and not claim.evidence_ids:
            raise ValueError("inferences require supporting evidence ids")
        if claim.level == "beyond-EXAFS" and (not claim.limitations or claim.quantities):
            raise ValueError("beyond-EXAFS claims must state limitations and cannot add quantities")
        if claim.level == "fitted" and not claim.quantities:
            raise ValueError("fitted claims require explicit supported field references")
        if claim.level == 'fitted' and claim.source_quotes:
            raise ValueError('Source quotations belong in a separate context/literature or limited inferred claim, not a fitted measurement claim')
        if claim.level == 'inferred' and claim.quantities and claim.source_quotes and not claim.limitations:
            raise ValueError('Fit/source comparisons require explicit limitations separating model-conditional fit values from source-only context')
        for quote in claim.source_quotes:
            source = known.get(quote.evidence_id, {})
            if quote.evidence_id not in claim.evidence_ids or source.get("kind") not in {"context", "literature"}:
                raise ValueError("source quotations require a supplied context/literature source")
            source_quote_text(quote,bundle)
        audit_report_references(claim.text, bundle, claim=claim,identifiers=names)
        for limitation in claim.limitations:
            # Legacy literal warnings remain readable only on exact equality to
            # an authoritative warning bound to this claim's selected fit.
            # No substring masking can qualify an added numeric assertion.
            bound_warning = any(limitation == entry['text'] and entry['evidence_id'] in claim.evidence_ids
                                for entry in warnings.values())
            if not bound_warning:
                audit_report_references(limitation, bundle, claim=claim,identifiers=names)
        for q in claim.quantities:
            if claim.level not in {"fitted", "inferred"}:
                raise ValueError("fitted field references cannot be attributed to a context/literature grade. "
                    "For a fit/source comparison use level='inferred', preserve both fit/source evidence_ids and the bound quantities/source_quotes, "
                    "and state explicit limitations. Do not remove quantities while retaining {qN} placeholders. "
                    "Alternatively split the fitted-value and source-only statements into separate claims.")
            if q.evidence_id not in claim.evidence_ids or known[q.evidence_id]["kind"] != "fitted":
                raise ValueError("quantitative claims must reference the selected fit")
            meta = bundle["quantity_catalog"].get(q.field)
            if meta is None:
                raise ValueError("quantity field has no path-specific numeric contract")
            if (q.value is not None and q.value != meta["value"]) or (q.unit is not None and q.unit != meta["unit"]):
                raise ValueError("quantity or unit differs from the selected fit")
            if "ms_effective_length_is_not_pair_distance_or_cn" in meta["reasons"]:
                raise ValueError("MS effective path length is not pair distance/coordination number")
            if q.scope == "supported" and (not meta["supported"] or meta["role"] == "reference_structure"):
                raise ValueError("quantity is unsupported for measured use: " + ", ".join(meta["reasons"]))
            if q.scope == "reference" and meta["role"] != "reference_structure":
                raise ValueError("reference scope requires a fixed structure field")
            if q.scope != "supported" and (claim.level != "inferred" or not claim.limitations):
                raise ValueError("diagnostic/reference quantities require inferred grade and explicit limitations")
            if meta["role"] == "effective_ms_length":
                _audit_ms_length_scope(claim.text)


def _audit_ms_length_scope(text):
    """Allow a direct denial of pair/CN use, without waiving an affirmation."""
    forbidden = list(re.finditer(r'(?i)bond length|pair distance|coordination number|原子对距离|键长|配位数', text))
    if not forbidden:
        return
    if not re.search(r'(?i)effective\s+(?:MS\s+)?(?:path\s+)?length|有效(?:\s*MS\s*)?路径长度|有效\s*MS\s*长度', text):
        raise ValueError('MS effective length must be described as effective path length')
    en = (r"\b(?:not|never|cannot|can't|isn't|should not|must not|do not)\s+"
          r'(?:(?:be|a|an|the|as|reported|presented|treated|interpreted|described|considered|regarded|quoted|used|called|report|present|treat|interpret|describe|call|it|this)\s+){0,8}$')
    zh = (r'(?:不是|并非|不能|不可|不得|不应|不要|未|没有|不)'
          r'(?:(?:对应|等于|代表|构成|用作|作为|当作|视为|解释为|报告为|引用为|(?:把|将)(?:其|它|此量|该量)(?:作为|当作|视为))\s*)*'
          r'(?:(?:独立的?|实测的?|本样品的?)\s*)*$')
    previous = None
    for term in forbidden:
        before = re.split(r'[;；。.!?\n,，]', text[:term.start()])[-1]
        denial = re.search(en, before, re.I) or re.search(zh, before)
        coordinated_denial = previous is not None and re.fullmatch(r'\s+(?:or|nor)\s+(?:an?\s+)?', text[previous.end():term.start()], re.I)
        double = re.search(r'(?i)\b(?:not|never|cannot)\s+(?:not|never|cannot)\b|(?:不是|并非|不)(?:不能|不可|不得|不应|不|非|未|没有)', before)
        if not (denial or coordinated_denial) or double:
            raise ValueError('MS effective length must be described as effective path length; '
                'deny each bond-length/pair-distance/CN use explicitly, rather than negate an unrelated clause')
        previous = term


def validate_claims(proposal, bundle, identifiers=()):
    ids = [claim.claim_id for claim in proposal.claims]
    if len(ids) != len(set(ids)):
        raise ValueError('duplicate claim ids')
    errors = []
    invalid_ids = []
    for claim in proposal.claims:
        try:
            _validate_claim_batch(Proposal(report='Individual claim check', claims=[claim], addressed_issue_ids=[]), bundle,
                                  identifiers=[*ids,*proposal.addressed_issue_ids,*identifiers])
        except ValueError as exc:
            errors.append(claim.claim_id + ': ' + str(exc))
            invalid_ids.append(claim.claim_id)
    if errors:
        raise ItemValidationError('Claim errors: ' + '; '.join(errors), 'claims', invalid_ids)
    # A qualitative summary may name objects from its own validated claims.
    # Validate the claims first so an invalid source/value cannot grant that
    # summary a metadata exception. This does not admit numerical values.
    names=_source_bound_claim_names(proposal.claims,bundle)
    audit_report_references(proposal.report, bundle,
        identifiers=[*ids,*proposal.addressed_issue_ids,*identifiers,*names])


def validate_review(review, claims, previous_issues):
    known_claims = {c["claim_id"] for c in claims}
    if set(review.reviewed_claim_ids) != known_claims:
        raise ValueError("review must cover every claim")
    issue_ids = [i.issue_id for i in review.issues]
    if len(issue_ids) != len(set(issue_ids)):
        raise ValueError("duplicate issue ids")
    if any(i.claim_id not in known_claims for i in review.issues):
        raise ValueError("issue references unknown claim")
    # An omitted issue stays open: disappearance is not resolution.
    prior = {i["issue_id"]: i for i in previous_issues}
    for issue in review.issues:
        if issue.issue_id not in prior and issue.status == "resolved":
            raise ValueError("new issues cannot arrive already resolved")
        if issue.issue_id in prior and issue.claim_id != prior[issue.issue_id]["claim_id"]:
            raise ValueError("issue changed its target claim")


def mandatory_appendix(bundle):
    warnings = bundle["mandatory_warnings"]
    return ("\n\n### 必须保留的限制 / Mandatory limitations\n" +
            "\n".join("- " + w for w in warnings)) if warnings else ""


def review_reference_identifiers(claims, bundle, identifiers=()):
    """Review objects come only from sources bound by revalidated claims."""
    parsed=[Claim.model_validate(c) for c in claims]
    if parsed:
        validate_claims(Proposal(report='Review reference revalidation',claims=parsed,addressed_issue_ids=[]),bundle,identifiers=identifiers)
    return _source_bound_claim_names(parsed,bundle)


def _source_bound_claim_names(parsed,bundle):
    """Pure metadata extraction; callers must already validate all claims."""
    names=set()
    for claim in parsed:
        for eid in claim.evidence_ids:
            source=bundle['items'].get(eid,{})
            if source.get('kind') not in {'context','literature'}:continue
            content=source.get('content','').replace('–','-').replace('−','-').replace('₄','4')
            for name in re.findall(r'(?<![A-Za-z0-9_])[A-Z][a-z]?[-]N[1-8](?![A-Za-z0-9_])',content):
                names.update([name,name.replace('-','–')])
            names.update(source_document_labels(source.get('content','')))
    return sorted(names)


def validated_debate_reference_identifiers(debate,bundle,max_rounds=None):
    """Names of actual revalidated upstream records, never new measurement authority."""
    if not debate:return []
    parsed=[Claim.model_validate(c) for c in debate.get('claims',[])]
    if not parsed:return []
    count=debate.get('count',0)
    if type(count) is not int or count<0:raise ValueError('Invalid executed debate count')
    rounds=(count+1)//2
    if max_rounds is not None:rounds=min(rounds,max_rounds)
    issues=[Issue.model_validate(i).issue_id for i in debate.get('issues',[])]
    names=[c.claim_id for c in parsed]+issues+['Round_'+str(i) for i in range(1,rounds+1)]
    validate_claims(Proposal(report='Upstream claim revalidation',claims=parsed,addressed_issue_ids=[]),bundle,identifiers=names)
    return names


def _audit_cn_measurement_scope(clause, allow_conditional_measurement=True):
    """A negation must deny this measurement predicate, not an unrelated fact."""
    subjects = list(re.finditer(r'(?<![A-Za-z0-9_])(?:CN|coordination[ _]number)(?![A-Za-z0-9_])|配位数', clause, re.I))
    independent_pattern=(
        r'independent(?:ly)?\s+(?:measur\w*|determin\w*)|(?:measur\w*|determin\w*)\s+independent(?:ly)?'
        r'|independent\s+(?:CN|coordination(?:[ _]number)?)\s+(?:measurement|determination)'
        r'|独立(?:测量|测得|测定)|独立的?(?:CN|配位数?)(?:测量|测定)')
    pattern=independent_pattern
    if not allow_conditional_measurement:
        pattern+=r'|\b(?:measured|measurement|measurements|determined|determination)\b|实测|测得|测定|测量(?:值|量)?'
    predicates=list(re.finditer(pattern,clause,re.I))
    en_modifiers = r"(?:(?:be|been|being|an?|the|as|reported|presented|treated|interpreted|considered|regarded|quoted|cited|used|described|certified|established|direct|true|truly)\s+){0,8}$"
    en_denial = r"(?:(?:\bnot|\bnever|\bcannot|\bcan't|\bisn't|\bwasn't)\s+|(?:\bunsupported|\bnot\s+supported)\s+for\s+)" + en_modifiers
    zh_modifiers = r'(?:\s*(?:作为|被|视作|视为|当作|用于|报告为|描述为|认定为|呈现为|提升为|升级为|构成|算作|一项|带(?:误差(?:棒)?|不确定度)的|实测的|本样品(?:的)?|当前样品(?:的)?|独立\s*S[0₀](?:\^?2|²)|的|可|用作|(?:将|把)(?:其|它|该量|此量|代理值|振幅代理(?:量|值)?|幅度代理(?:量|值)?)))*\s*$'
    zh_denial = (r'(?:不是|并非|不能|无法|不可|不应|不得|不要|未被|未|没有|不构成|不具备|不具有|不支持|缺乏|不足以|不会|不|非)'
        + zh_modifiers)
    for predicate in predicates:
        # Measurement conditions are a preprocessing context noun, not a
        # claim that the nearby CN proxy was measured. A later independent
        # measurement predicate in the same sentence is still checked.
        if re.match(r'(?i)\s*(?:条件|conditions\b)', clause[predicate.end():]) and not re.fullmatch(independent_pattern, predicate[0], re.I):
            continue
        # A planned measurement OF a standard is a calibration operation, not
        # the nearby current-sample CN. Other measurement predicates, including
        # an independent-CN assertion in the same clause, still undergo checks.
        if (not re.fullmatch(independent_pattern,predicate[0],re.I)
                and (re.search(r'(?:标准样|标样|标准箔|参考箔)(?:的)?\s*$',clause[:predicate.start()])
                     or re.match(r'\s*(?:的\s*)?(?:合格|已认证)?(?:[A-Z][a-z]?\s*)?(?:参考(?:箔|样品|样|标准)?|标准样|标样|标准箔)',clause[predicate.end():]))
                and re.search(r'下一步|优先级|建议|计划|需要',clause)):
            continue
        if (predicate[0].lower() in {'measurement','测量'}
                and re.search(r'(?i)(?:与|和|\bversus|\bvs\.?)\s*$',clause[:predicate.start()])
                and re.match(r'\s*(?:的)?(?:区分|区别|比较|差异|distinction\b|comparison\b)',clause[predicate.end():],re.I)):
            continue
        relevant = [s for s in subjects if
            0 <= predicate.start()-s.end() <= 60 or 0 <= s.start()-predicate.end() <= 25
            or predicate.start() <= s.start() < predicate.end()]
        if not relevant:
            continue
        subject = min(relevant, key=lambda s: min(abs(predicate.start()-s.end()), abs(s.start()-predicate.end())))
        independent=bool(re.fullmatch(independent_pattern,predicate[0],re.I))
        # Only the phrase immediately governing the predicate may negate it.
        # This rejects "CN is measured ... not sensitive to the window" and
        # "uncertainty is not missing and CN is measured" alike.
        before_predicate = clause[:predicate.start()]
        denied_promotion = re.search(r'(?:未|没有|不能|不应|不得|拒绝)(?:把|将)[^;；。.!?\n,，]{0,40}'
            r'(?:冒充|伪称为|宣称为|表述为|描述为|当作|当成|当|视为|作为|提升为|升级为)\s*'
            r'(?:(?:(?i:CN|coordination[ _]number)|配位数|S[0₀](?:\^?2|²))\s*(?:或|和|及|、)?\s*){0,3}$',before_predicate)
        if denied_promotion and not re.search(r'(?:不是|并非|不)\s*$',before_predicate[:denied_promotion.start()]):
            continue
        # This predicate describes a diagnostic/reference item, rather than the
        # nearby CN mentioned in a list of already-qualified conclusions.
        if re.search(r'(?:诊断量|参考量)(?:不是|不属于|非|并非)(?:独立)?结构\s*$', before_predicate):
            continue
        local = before_predicate[max(subject.start(), 0):] if subject.start() < predicate.start() else before_predicate
        direct_denial = bool(re.search(en_denial, local, re.I) or re.search(zh_denial, local)
            or re.search(r'\b(?:non[- ]|no\s+)$', local, re.I))
        # A review can deny that a proxy was promoted, using an anaphor and
        # a coordinated literature-value clause. Only this controlled denial
        # chain governs the predicate; unrelated negatives do not qualify it.
        no_promotion = re.search(r'(?:未|没有)(?:出现|发现)(?:把|将)(?:振幅代理|幅度代理)(?:量|值)?'
            r'(?:当作|作为|视为)(?:(?:独立)?配位)?'
            r'(?:测量\s*[、,，]\s*或?(?:把|将)文献值(?:当作|作为|视为)(?:本样品|当前样品))?\s*$',local)
        if no_promotion and not re.search(r'(?:不是|并非|不)\s*$',local[:no_promotion.start()]):
            direct_denial=True
        double_en = r"\b(?:not|never|cannot|can't)\s+(?:not|never|cannot|can't|non[- ])\s*" + en_modifiers
        double_zh = r'(?:不是|并非|不)(?:不能|无法|不可|不应|不得|不会|不要|不具备|不具有|不支持|缺乏|不足以|不|非|未|未经|没有)' + zh_modifiers
        if (re.search(double_en,local,re.I) or re.search(double_zh,local)
                or re.search(r'\bnot\s+(?:unsupported|not\s+supported)\s+for\s+'+en_modifiers,local,re.I)):
            direct_denial=False
        before_subject = clause[:subject.start()]
        between = clause[subject.end():predicate.start()] if subject.end() < predicate.start() else ''
        # An explicitly metalinguistic warning describes how wording may be
        # misread, not an assertion that CN was measured. Restrict it to this
        # immediately adjacent predicate; any subsequent affirmation is
        # checked separately and cannot inherit the warning's scope.
        annotation_prefix=clause[:min(subject.start(),predicate.start())]
        annotation=bool(re.search(
            r'(?:易被读作|容易被读作|可能被读作|易被误读为|可能被误读为|被误读为|被误解为)\s*$'
            r'|(?i:\b(?:could|may|might)\s+be\s+(?:misread|misinterpreted)\s+as\s+(?:an?\s+)?)$',annotation_prefix)
            and re.fullmatch(r'\s*(?:(?:的|独立(?:的)?|本样品(?:的)?|当前样品(?:的)?)\s*)*',between))
        prefix_denial = bool(re.search(r'(?i)\b(?:do not|never|cannot|should not|must not|don\'t)\s+(?:report|treat|present|describe|call|promote)\s*$', before_subject)
            or re.search(r'(?:未|不|不要|不能|不得|不应|不应该)(?:把|将|声称|报告|认定)[^;；。.!?\n,，]{0,50}$', before_subject)
            or re.search(r'(?:未发现|未出现|没有发现|没有出现)(?:把|将)[^;；。.!?\n,，]{0,30}$',before_subject)
            or re.search(r'(?:不是|并非|不能|无法|不可|不应|不得)(?:作为|视为|当作|认定为|报告为)\s*$',before_subject)
            or re.search(r'(?:不能|不得|不可|不应)(?:引用|采用|使用|报告)(?:任何|这些|该|本)?\s*$',before_subject))
        # Govern the particular CN measurement predicate, including negation
        # that precedes its subject. Do not let an earlier unrelated denial or
        # a double negation qualify a later affirmative measurement.
        comparison_denial = re.search(r'(?:不等于|不等同于|不意味着|不代表|并不代表|未被提升为|亦未被提升为)\s*$', before_subject)
        promotion_denial = re.search(
            r'(?:没有|未发现|未出现)(?:任何)?(?:论点|命题|结论|表述|内容|报告)?(?:把|将)'
            r'[^;；。.!?\n,，]{0,60}(?:当作|作为|视为|提升为|升级为)(?:已)?'
            r'(?:(?:本样品|当前样品)(?:的)?)?(?:(?:独立)?(?:配位数|CN)(?:的)?)?\s*$',
            before_predicate)
        for match, governed in [(comparison_denial, before_subject), (promotion_denial, before_predicate)]:
            if match and not re.search(r'(?:不是|并非|不)\s*$', governed[:match.start()]):
                prefix_denial = True
        if prefix_denial and re.search(r'\band\b|\bbut\b|\bnot\b|非独立|未经|且|却|仍|但是', between, re.I):
            prefix_denial = False
        if re.search(double_zh,before_subject) or re.search(
                r"(?i)\b(?:not|never|cannot|can't)\s+(?:not|never|cannot|can't)\s+(?:report|treat|present|describe|call|promote)\s*$",before_subject):
            prefix_denial=False
        target_end=max(subject.end(),predicate.end())
        after_predicate = clause[target_end:]
        methodological_requirement = (not independent and predicate[0].lower() in {'measurement','measurements','determination','测量','测量值','测量量'}
            and re.match(r'(?i)\s*(?:requires?\b|needs?\b|depends on\b|需要|需|要求|依赖)',after_predicate))
        rejection = bool(re.match(r'(?i)\s*(?:(?:is|would be)\s+)?(?:forbidden|invalid|incorrect|wrong|not allowed)\b', after_predicate)
            or re.match(r'\s*(?:(?:并附|附|带有)(?:误差棒|误差|不确定度))?'
                r'(?:来)?(?:引用|呈现|报告|陈述|描述|表述)?(?:的?(?:做法|形式|报告|呈现|说法|陈述|表述|处理))?'
                r'\s*[,，]?\s*(?:均|都)?(?:是|为|属|属于|构成|则是)?(?:明确|明显|溯源)?'
                r'(?:违规|错误|不正确|不允许|违反(?:溯源|资格|证据)(?:约束|规则|要求))', after_predicate))
        if not (direct_denial or prefix_denial or rejection or methodological_requirement or annotation):
            detail='; offending predicate='+repr(predicate[0])+' in clause '+repr(clause[:180])
            if independent:
                raise ValueError("CN is a conditional model/calibration quantity, not an independent measurement; negate this specific measurement predicate rather than an unrelated clause. "
                    "For repair copy the supplied cn_limitation building block, or use exactly 'CN is not an independent measurement'."+detail)
            raise ValueError("CN is unsupported for measured use; a supported unrelated field cannot authorize a CN measurement claim. "
                "For repair copy the supplied cn_limitation building block, or use exactly 'CN is an amplitude proxy, not a measurement'."+detail)


def audit_report_references(text, bundle, claim=None, identifiers=()):
    """No free fitted numbers: typed references are filled only by the host.

    Chemical formulae, evidence ids, ordered-list markers and source-bound
    publication years are names/context, not numerical fit assertions.
    """
    known_sources = {v.get("source") for v in bundle["items"].values() if v["kind"] == "literature"}
    if any(s.strip() not in known_sources for s in re.findall(r"\[Source:\s*([^\]]+)\]", text)):
        raise ValueError("Report cited a source that was not supplied")
    if any(fid not in bundle["items"] for fid in re.findall(r"\[(fit:[^\]]+)\]", text)):
        raise ValueError("Report cited a fit that was not selected")
    named_ids=re.findall(r'(?<![A-Za-z0-9_])(?:fit|literature|context):[A-Za-z0-9_-]+',text)
    if any(eid not in bundle['items'] for eid in named_ids):
        raise ValueError('Report used an unknown plain-text evidence id')
    native_ids=re.findall(r'(?<![A-Za-z0-9_])fit_[a-f0-9]{10}(?![A-Za-z0-9_])',text)
    if any(fid!=bundle.get('selected_fit_id') for fid in native_ids):
        raise ValueError('Report used a native fit id that was not selected')
    named_excerpts=re.findall(r'(?<![A-Za-z0-9_])excerpt_[a-f0-9]{24}(?![A-Za-z0-9_])',text)
    exact_excerpts=source_excerpt_catalog(bundle['items']) if named_excerpts else {}
    if any(identifier not in exact_excerpts for identifier in named_excerpts):
        raise ValueError('Report named an unknown source excerpt id')
    named_warnings = re.findall(r'(?<![A-Za-z0-9_])warning_[a-f0-9]{24}(?![A-Za-z0-9_])',text)
    known_warnings = warning_catalog(bundle) if named_warnings else {}
    if any(identifier not in known_warnings for identifier in named_warnings):
        raise ValueError('Report named an unknown native warning reference')
    scrubbed = _scrub_bound_window_settings(text,bundle) if claim is None else text
    if claim:
        def bound_inverse_unit(match):
            index=int(match['index'])
            if index>=len(claim.quantities):return match[0]
            q=claim.quantities[index];meta=bundle.get('quantity_catalog',{}).get(q.field,{})
            if q.evidence_id=='fit:'+str(bundle.get('selected_fit_id')) and meta.get('unit')=='angstrom^-1':
                return match['reference']+' HOST_BOUND_UNIT'
            return match[0]
        # Only the unit immediately following a typed, unit-correct binding
        # is a label. Bare values and wrong-dimension units remain rejected.
        scrubbed=re.sub(r'(?P<reference>\{q(?P<index>\d+)\})\s*(?:Å⁻¹|Å\^-1|å⁻¹|å\^-1|埃⁻¹|埃\^-1|angstrom\^-1)(?![A-Za-z0-9_])',
            bound_inverse_unit,scrubbed)
    for token in re.findall(r"\{([qs])(\d+)\}", text):
        values = (claim.quantities if token[0] == "q" else claim.source_quotes) if claim else []
        if int(token[1]) >= len(values):
            raise ValueError("unbound numeric/source placeholder {" + ''.join(token) + "}" +
                ("; report summaries/headings/review prose have no quantities: move templates into claims[].text" if claim is None else
                 "; each claim has its own quantities/source_quotes arrays, with indices restarting locally"))
    scrubbed = re.sub(r"\{[qs]\d+\}", "BOUND", scrubbed)
    scrubbed = re.sub(r"\[Source:\s*[^\]]+\]|\[fit:[^\]]+\]", "SOURCE", scrubbed)
    for identifier in [*bundle['items'],bundle.get('selected_fit_id') or '',*named_excerpts,*named_warnings]:
        if identifier:
            scrubbed=re.sub(r'(?<![A-Za-z0-9_-])'+re.escape(identifier)+r'(?![A-Za-z0-9_-])','SOURCE_ID',scrubbed)
    named_source_contents=[]
    for eid,item in bundle['items'].items():
        if item['kind'] not in {'context','literature'} or claim and eid not in claim.evidence_ids:
            continue
        content=str(item.get('content',''))
        named_source_contents.append(content)
        if item['kind']=='literature':
            # A short source hash is an identifier only when explicitly
            # introduced as a source and uniquely resolves to a visible ID.
            suffix=eid.split(':')[-1]
            if (re.fullmatch(r'[a-f0-9]{12,64}',suffix)
                    and sum(k.split(':')[-1]==suffix for k in bundle['items'])==1):
                scrubbed=re.sub(r'(?P<prefix>文献\s+|\breference\s+)'+re.escape(suffix)+r'(?![A-Za-z0-9_])',
                    lambda m:m['prefix']+'BOUND_SOURCE_ID',scrubbed,flags=re.I)
        for label in source_material_labels(content):
            # Metadata names grant no authority for a subsequent assigned
            # value. Keep the ordinary numeric/measurement audit intact.
            scrubbed=re.sub(r'(?<![A-Za-z0-9_])'+re.escape(label)+r'(?![A-Za-z0-9_])','BOUND_SOURCE_MATERIAL_NAME',scrubbed)
        source_name=item.get('source')
        if isinstance(source_name,str) and source_name and source_name in scrubbed:
            scrubbed=scrubbed.replace(source_name,'BOUND_SOURCE_NAME')
        for label in re.findall(r'(?<![A-Za-z0-9_])(?:BL|BM|ID)\d{1,3}[A-Za-z]?\d?[A-Za-z]?(?![A-Za-z0-9_])',content):
            scrubbed=re.sub(r'(?<![A-Za-z0-9_])'+re.escape(label)+r'(?![A-Za-z0-9_])','BOUND_BEAMLINE_NAME',scrubbed)
    def bibliographic_reference(match):
        literal='['+match[1]+']'
        return 'BOUND_SOURCE_REFERENCE' if any(literal in source for source in named_source_contents) else match[0]
    scrubbed=re.sub(r'(?i)(?:文献|参考文献|\breference|\bref\.?)\s*\[(\d{1,4})\]',bibliographic_reference,scrubbed)
    # A counted list of named bindings describes report metadata, not a
    # measured parameter. Admit it only when the declared count matches the
    # explicitly enumerated names; an assignment such as "sigma2 为三个"
    # does not have this grammar and remains subject to the value guard.
    binding_name=r'(?:键长|距离|位移|无序度|σ²|sigma2|CN|R)'
    binding_counts={'一':1,'二':2,'两':2,'三':3,'四':4,'五':5,'六':6,'七':7,'八':8,'九':9}
    def binding_count(match):
        names=re.split(r'\s*[、，,]\s*',match['names'])
        count=binding_counts.get(match['count']) or int(match['count'])
        if len(names)==count and len(set(names))==count:
            return match['names']+' NAMED_BINDINGS'
        raise ValueError('declared binding count differs from its enumerated field names')
    scrubbed=re.sub(r'(?P<names>'+binding_name+r'(?:\s*[、，,]\s*'+binding_name+r'){1,7})'
        r'\s*(?P<count>[一二两三四五六七八九1-9])\s*个绑定(?:数量|量|字段)',binding_count,scrubbed)
    # Site numbers and method tags are exact source-bound names. Numeric
    # assignments still require Quantity references; arbitrary site names and
    # altered assumptions are never admitted by this identity exception.
    for item in bundle['items'].values():
        if item['kind'] != 'fitted':
            continue
        content = item['content']
        # Short group labels are aliases only for unique native primary-shell
        # variance parameters. Their values still require bound quantities.
        if re.search(r'(?i)方差|分组|参数|variance|parameter|group', text):
            groups = (((content.get('model_review') or {}).get('primary_shell_variance_review') or {}).get('definition') or {}).get('groups', [])
            aliases = {}
            for group in groups:
                parameter = group.get('parameter', '')
                match = re.fullmatch(r'ss_primary_s\d+_[A-Z][a-z]?_(g\d{1,4})', parameter)
                if match and parameter in content.get('params', {}):
                    aliases.setdefault(match[1], set()).add(parameter)
            for alias, parameters in aliases.items():
                if len(parameters) == 1:
                    literal_assignment = (r'\s*(?:(?:方差|variance)\s*)?(?:参数|parameter)?\s*'
                        r'(?:为|是|等于|取值为|值为|约为|=|is|equals?)\s*'
                        r'(?:[零一二三四五六七八九十百]+|(?:zero|one|two|three|four|five|six|seven|eight|nine|ten)\b)')
                    if re.search(r'(?<![A-Za-z0-9_])'+re.escape(alias)+r'(?![A-Za-z0-9_])'+literal_assignment,scrubbed,re.I):
                        raise ValueError('written numeric native group assignment requires a bound quantity')
                    scrubbed = re.sub(r'(?<![A-Za-z0-9_])'+re.escape(alias)+r'(?![A-Za-z0-9_])',
                                      'NATIVE_VARIANCE_GROUP', scrubbed)
        # A path label/file names an actual selected path; its digits are not
        # distances or populations. Unknown paths and following values remain
        # unbound and are rejected by the ordinary guard.
        paths=[*content.get('shells',[]),*content.get('multiple_scattering_paths',[])]
        labels={p.get(key) for p in paths for key in ('path_label','path_file') if isinstance(p.get(key),str)}
        for label in labels:
            if re.fullmatch(r'(?:site\d+_)?feff\d{4}(?:\.dat)?',label):
                scrubbed=re.sub(r'(?<![A-Za-z0-9_.-])'+re.escape(label)+r'(?![A-Za-z0-9_.-])','NATIVE_PATH_ID',scrubbed)
        if re.search(r'(?i)表达式|模型约束|参数约束|expression|parameterization|model constraint', text):
            for path in paths:
                for expression in (path.get('parameter_expressions') or {}).values():
                    if not isinstance(expression,str) or len(expression)>100:
                        continue
                    tokens=re.findall(r'\d+(?:\.\d+)?|[A-Za-z_]\w*|[()+*/^.-]',expression)
                    names=[t for t in tokens if re.fullmatch(r'[A-Za-z_]\w*',t)]
                    if (not names or not set(names).issubset(content.get('params',{}))
                            or ''.join(tokens)!=re.sub(r'\s+','',expression)):
                        continue
                    symbols={'*':r'[*·×]','/':r'[/÷]','-':r'[-−]'}
                    pattern=r'\s*'.join(symbols.get(t,re.escape(t)) for t in tokens)
                    scrubbed=re.sub(r'(?<![A-Za-z0-9_.*·×/÷^+-])'+pattern+r'(?![A-Za-z0-9_.*·×/÷^+-])',
                        'NATIVE_MODEL_EXPRESSION',scrubbed)
        sites = {s.get('site_index') for s in content.get('shells', [])}
        sites.update(s.get('site_index') for s in content.get('structure', {}).get('sites', []))
        for site in sites:
            if type(site) is int:
                scrubbed = re.sub(r'(?i)(?<![A-Za-z0-9_])(?:site|位点)\s*' + str(site) + r'(?![A-Za-z0-9_])', 'SITE_ID', scrubbed)
        method = content.get('s02_method')
        if isinstance(method, str) and (claim is None or claim.level == 'inferred' and claim.limitations):
            scrubbed = re.sub(r'(?<![A-Za-z0-9_.])' + re.escape(method) + r'(?![A-Za-z0-9_.])', 'METHOD_TAG', scrubbed)
        names=[content.get('scientific_core_version'),content.get('scientific_model')]
        model=content.get('model_config') or {}
        names.extend(model.get(k) for k in ('id','model_id','version'))
        names.append((content.get('fit_inputs') or {}).get('model_id'))
        if isinstance(content.get('scientific_model'),dict):
            names.extend(content['scientific_model'].get(k) for k in ('id','model_id','version'))
        for name in names:
            if isinstance(name,str) and re.match(r'[A-Za-z_]',name):
                scrubbed=re.sub(r'(?<![A-Za-z0-9_.])'+re.escape(name)+r'(?![A-Za-z0-9_.])','MODEL_ID',scrubbed)
    if claim:
        for eid in [*claim.evidence_ids, claim.claim_id, bundle.get('selected_fit_id') or '']:
            if not eid:
                continue
            scrubbed = re.sub(r"(?<![A-Za-z0-9_-])" + re.escape(eid) + r"(?![A-Za-z0-9_-])", "SOURCE", scrubbed)
        for quote in claim.source_quotes:
            if quote.excerpt_id:
                source_quote_text(quote,bundle)
                scrubbed=scrubbed.replace(quote.excerpt_id,'SOURCE_SPAN_ID')
        for eid in claim.evidence_ids:
            source=bundle['items'].get(eid,{})
            if source.get('kind') in {'context','literature'}:
                for label in source_document_labels(source.get('content','')):
                    scrubbed=re.sub(r'(?<![A-Za-z0-9_])'+re.escape(label)+r'(?![A-Za-z0-9_])','SOURCE_DOCUMENT_LABEL',scrubbed,flags=re.I)
    # Exact catalog field names are identifiers. Their assigned values are
    # still checked: removing 'sigma2' from 'sigma2 = 99' leaves the free 99.
    field_names = set(bundle.get('quantity_catalog', {}))
    def field_paths(value,path=''):
        if isinstance(value,dict):
            for key,child in value.items():
                child_path=path+'.'+key if path else key
                yield child_path
                yield key
                yield from field_paths(child,child_path)
        elif isinstance(value,list):
            for i,child in enumerate(value):
                child_path=path+'.'+str(i)
                yield child_path
                yield from field_paths(child,child_path)
    for item in bundle['items'].values():
        if item['kind']=='fitted':field_names.update(field_paths(item['content']))
    field_names.update(name.rsplit('.', 1)[-1] for name in field_names.copy())
    # A review may abbreviate several actual shell paths with slash-separated
    # indices. Expand only if EVERY named scalar is in the numeric catalog.
    # Keep a full first path for the subsequent written-assignment guard;
    # simply erasing the suffix would hide a spelled value assigned to it.
    def catalog_path_list(match):
        paths=[match[1]+'.'+index+'.'+match[3] for index in match[2].split('/')]
        return paths[0] if all(p in bundle.get('quantity_catalog',{}) for p in paths) else match[0]
    scrubbed=re.sub(r'(?<![A-Za-z0-9_.])(shells|multiple_scattering_paths)\.(\d+(?:/\d+)+)\.([A-Za-z_][A-Za-z0-9_]*)(?![A-Za-z0-9_.])',
                    catalog_path_list,scrubbed)
    before_field_names = scrubbed
    for name in sorted(field_names, key=len, reverse=True):
        # A literal escaped field name cannot match if absent. Avoid regex
        # compilation/cache churn for thousands of unmentioned FEFF paths.
        if name in scrubbed and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.-]*',name) and re.search(r'\d', name):
            scrubbed = re.sub(r"(?<![A-Za-z0-9_.])" + re.escape(name) + r"(?![A-Za-z0-9_.])", 'FIELD', scrubbed)
    aliases={}
    for identifier in identifiers:
        source_name=re.fullmatch(r'[A-Z][a-z]?[-–]N[1-8]',identifier)
        known_name=source_name and any(identifier.replace('–','-') in str(item.get('content','')).replace('–','-').replace('−','-').replace('₄','4')
            for item in bundle['items'].values() if item['kind'] in {'context','literature'})
        known_name=known_name or any(identifier in source_document_labels(str(item.get('content','')))
            for item in bundle['items'].values() if item['kind'] in {'context','literature'})
        if not re.fullmatch(r"[A-Za-z][A-Za-z0-9_-]{0,63}", identifier) and not known_name:
            raise ValueError('invalid declared review identifier')
        scrubbed = re.sub(r"(?<![A-Za-z0-9_-])" + re.escape(identifier) + r"(?![A-Za-z0-9_-])", 'REVIEW_ID', scrubbed)
        round_name=re.fullmatch(r'Round_([1-9]\d*)',identifier)
        if round_name:
            scrubbed=re.sub(r'(?i)(?<![A-Za-z0-9_])Round[ _-]?'+round_name[1]+r'(?![A-Za-z0-9_])','DEBATE_ROUND',scrubbed)
        prefix=identifier.split('_',1)[0]
        if '_' in identifier and re.fullmatch(r'(?:prop|claim)[1-9]\d{0,2}[a-z]?',prefix,re.I):
            aliases.setdefault(prefix,set()).add(identifier)
    for prefix,full in aliases.items():
        if len(full)==1:
            scrubbed=re.sub(r'(?<![A-Za-z0-9_-])'+re.escape(prefix)+r'(?![A-Za-z0-9_-])','REVIEW_ID',scrubbed)
            ordinal=re.search(r'\d+[a-z]?$',prefix,re.I)[0]
            scrubbed=re.sub(r'(?:命题|论点|声明)\s*'+ordinal+r'(?![A-Za-z0-9])','REVIEW_ID',scrubbed)
    scrubbed = re.sub(r"(?m)^\s*\d+[.)、]\s*", "", scrubbed)
    scrubbed = re.sub(r'(?m)(^|[\n;；。])\s*优先级\s*[1-9]\d?\s*[:：]',r'\1PRIORITY_LABEL: ',scrubbed)
    # These are the three review headings in the host's challenger prompt.
    # These closed category names may occur in prose, slash lists or Chinese
    # headings. Their identity does not depend on the following punctuation.
    # A following measurement unit still makes the unbound number invalid;
    # assigned fit values elsewhere in the sentence remain checked below.
    scrubbed = re.sub(r'(?i)(?<![A-Za-z0-9_])(?:Lens\s+|透镜\s*)[1-3]'
        r'(?![A-Za-z0-9_.])(?!(?:\s*)(?:angstrom\b|dimensionless\b|eV\b|Å|埃|%))',
        'REVIEW_LENS',scrubbed)
    # This is the symbolic definition implemented by the host's gate, not
    # a freely supplied resolution value. Only that exact relation is admitted
    # when its diagnostic is present in the authoritative fit catalog.
    if 'validation.diagnostics.resolution_limit_angstrom' in bundle.get('quantity_catalog', {}):
        scrubbed = re.sub(r'(?:\bdR\b|\bdelta_R\b|ΔR|δR)\s*(?:~|≈|=)\s*(?:pi|π)\s*/\s*'
            r'\(\s*2(?:\.0)?\s*\*?\s*(?:dk|Δk|delta_k)\s*\)', 'HOST_RESOLUTION_RELATION',scrubbed)
    markers=list(re.finditer(r'\(([1-9]\d?)\)\s*(?=["\'“”‘’]*[A-Za-z\u4e00-\u9fff])',scrubbed))
    if len(markers)>=2 and [int(m[1]) for m in markers]==list(range(1,len(markers)+1)):
        for marker in reversed(markers):
            after=scrubbed[marker.end():].lstrip('"\'“”‘’')
            before=scrubbed[:marker.start()]
            if (not re.match(r'(?i)angstrom|eV\b|dimensionless|埃',after)
                    and not re.search(r'(?:[=＝]|(?i:\b(?:CN|R|RF|sigma2|r_factor|bond length|coordination number))|键长|配位数|σ²)'
                        r'\s*(?:(?i:is|was|equals?|of|about)|为|是|等于|约为|约|[:：])?\s*$',before)):
                scrubbed=scrubbed[:marker.start()]+'LIST_ITEM '+scrubbed[marker.end():]
    scrubbed = re.sub(r"(?<![A-Za-z0-9_])(?:L[1-4]|Layer[ -]?[1-4])(?![A-Za-z0-9_])", "STAGE", scrubbed, flags=re.I)
    scrubbed = re.sub(r'(?:第\s*[一二三四1-4]\s*层|层级\s*[-－]?\s*[1-4]|(?<!壳)层\s*[-－]?\s*[1-4])(?!\d)','STAGE',scrubbed)
    if claim:
        normalize = lambda s:s.replace('–','-').replace('−','-').replace('₄','4')
        source_text=' '.join(normalize(str(bundle['items'][eid].get('content',''))) for eid in claim.evidence_ids
            if eid in bundle['items'] and bundle['items'][eid]['kind'] in {'context','literature'})
        for motif in re.findall(r'(?<![A-Za-z0-9_])[A-Z][a-z]?[-–]N[1-8](?![A-Za-z0-9_])',scrubbed):
            if claim.level=='fitted' or claim.level in {'inferred','beyond-EXAFS'} and not claim.limitations:
                raise ValueError('A source-motif comparison using '+repr(motif)+' is not a fitted measurement: use a separate source-grade claim or an inferred claim with explicit limitations and both fit/source evidence ids.')
            if normalize(motif) in source_text:
                scrubbed=scrubbed.replace(motif,'SOURCE_MOTIF')
            else:
                matches=[eid for eid,item in bundle['items'].items() if item['kind'] in {'context','literature'}
                         and normalize(motif) in normalize(str(item.get('content','')))]
                raise ValueError('Source-bound motif name '+repr(motif)+' requires its actual context/literature evidence_id in this claim. '
                    +('Available matching source ids: '+', '.join(matches)+'. ' if matches else 'No supplied source names this motif. ')
                    +'Add the matching source with explicit limitations, or omit the motif; do not invent a numeric Quantity for a model name.')
    else:
        # A summary can explicitly reject transferring a supplied source model
        # to this sample without creating a source-backed active claim. Scope
        # this name-only exception to that exact denial sentence; affirmations
        # and names absent from supplied sources retain the ordinary checks.
        normalize=lambda s:s.replace('–','-').replace('−','-').replace('₄','4')
        motif_pattern=r'(?<![A-Za-z0-9_])[A-Z][a-z]?[-–]N[1-8](?![A-Za-z0-9_])'
        known_motifs={normalize(m) for item in bundle['items'].values() if item['kind'] in {'context','literature'}
            for m in re.findall(motif_pattern,normalize(str(item.get('content',''))))}
        def nontransfer_names(match):
            clause=match[0]
            nontransfer = (re.search(r'(?i)(?:仅|只)(?:作|用作|作为|供|用以)?(?:比较|对照|背景)|comparison\s+(?:only|background)',clause)
                and re.search(r'非(?:本样品|当前样品)(?:的)?事实|(?:不是|不代表|不构成)(?:任何)?(?:本样品|当前样品)'
                    r'|不(?:用于|用以|作为)[^;；。!?\n]{0,24}(?:本样品|当前样品)[^;；。!?\n]{0,16}(?:结论|证据|事实)',clause))
            incompatibility = re.search(r'(?:与|和)(?:本样品|当前样品)(?:的)?元素体系不匹配',clause)
            incompatible = (incompatibility and not re.search(r'(?:不是|并非|不)\s*$',clause[:incompatibility.start()])
                and re.search(r'(?:仅|只)(?:作|作为|用作)方法学警示',clause))
            # A supplied reference motif can also be explicitly denied use
            # for this sample's identity or numeric equivalence. The denial
            # must govern that use, not an unrelated clause or double denial.
            denied_use = re.search(r'(?:均)?(?:未被|没有被)(?:用于|用以|用作)\s*'
                r'(?:(?:本样品身份|本样品识别|数值等价)\s*(?:或|和|及|、)?\s*){1,3}',clause)
            nontransfer = nontransfer or (denied_use and not re.search(
                r'(?:不是|并非|不)\s*$',clause[:denied_use.start()]))
            if not (re.search(r'(?i)文献|参考卡|literature|reference',clause) and (nontransfer or incompatible)):
                return clause
            if re.search(r'(?:本样品|当前样品)[^,，;；。!?\n]{0,20}(?:是|为|具有|存在|属于|包含)'
                    r'[^,，;；。!?\n]{0,16}'+motif_pattern,clause):
                return clause
            return re.sub(motif_pattern,lambda m:'NONTRANSFERRED_SOURCE_MODEL_NAME'
                if normalize(m[0]) in known_motifs else m[0],clause)
        scrubbed=re.sub(r'[^;；。.!?\n]+',nontransfer_names,scrubbed)
    scrubbed = re.sub(r"(?i)S[0₀]\^?2|S[0₀]²|sigma\^?2|sigma²|σ\^?2|σ²|χ\^2|χ²|χ2|k\^[123]|k[¹²³]|(?<![A-Za-z0-9_])(?:delta_E0_eV|delta_E0|del_e0|dE0|E0|s02_method)(?![A-Za-z0-9_])|ΔE0|ΔE₀|1σ|(?<!\w)1[ -]sigma(?!\w)", "SYMBOL", scrubbed)
    scrubbed = re.sub(r'\b(?:CO2RR|N2RR|NO3RR)\b', 'REACTION', scrubbed)
    # Shell/site ordinals name the model component, not its measured value.
    # Scrub only the ordinal and its noun: a following '键长为九点九' remains
    # subject to the same numerical assertion checks as every other claim.
    scrubbed = re.sub(r"第\s*[零一二三四五六七八九十百\d]+\s*(?:近邻|壳层|位点|次尝试|条路径|个壳层|轮)", "COMPONENT", scrubbed)
    if claim and claim.level != 'fitted' and claim.limitations:
        scrubbed=re.sub(r'(?i)(?<![A-Za-z0-9_])[3-7]d(?=\s*(?:过渡金属|金属|transition\s+metals?\b|metals?\b))',
            'ORBITAL_FAMILY_LABEL',scrubbed)

    def formula(match):
        value = match[0]
        symbols = re.findall(r"[A-Z][a-z]?", value)
        valid = bool(symbols) and all(symbol in CHEMICAL_SYMBOLS for symbol in symbols)
        return "FORMULA" if valid and re.search(r"\d", value) and not value.startswith(("CN", "RF", "S0")) else value
    scrubbed = re.sub(r"(?<![A-Za-z0-9_])(?:[A-Z][a-z]?\d*){2,}(?![A-Za-z0-9_])", formula, scrubbed)
    atom = r'[A-Z][a-z]?(?:[1-9]\d{0,3})?'
    scrubbed = re.sub(r'(?<![A-Za-z0-9_])(?:'+atom+r'){1,8}'
        r'(?:\((?:'+atom+r'){1,8}\)[1-9]\d{0,3}){1,4}(?![A-Za-z0-9_])',formula,scrubbed)
    # An oxidation-state name bound to an actual comparison source is a
    # chemical label, just like a source-bound M-N motif. It grants no fitted
    # quantity authority; following energies, populations and CN stay audited.
    if claim and (claim.level in {'context','literature'} or
            claim.level in {'inferred','beyond-EXAFS'} and claim.limitations):
        oxidation = r'(?<![A-Za-z0-9_])([A-Z][a-z]?)(?:\(([0-8])\)|([0])|([⁰¹²³⁴⁵⁶⁷⁸])(?:[⁺⁻])?)(?![A-Za-z0-9_])'
        def label_key(match):
            return (match[1], (match[2] or match[3] or match[4]).translate(str.maketrans('⁰¹²³⁴⁵⁶⁷⁸','012345678')))
        source_labels = {label_key(m) for m in re.finditer(oxidation, source_text) if m[1] in CHEMICAL_SYMBOLS}
        scrubbed = re.sub(oxidation, lambda m:'SOURCE_OXIDATION_LABEL'
            if m[1] in CHEMICAL_SYMBOLS and label_key(m) in source_labels else m[0], scrubbed)
    complementary_proposal = bool(claim and claim.level != 'fitted' and claim.limitations
        and re.search(r'(?i)优先级|优先|建议|计划|下一步|拟开展|propos\w*|recommend\w*|planned|next\s+(?:step|measurement)', text))
    if claim and claim.limitations and ((claim.level == 'beyond-EXAFS' and not claim.quantities) or complementary_proposal):
        # Orbital names in an explicitly limited complementary-technique
        # proposal do not assert fitted numbers or measured occupations.
        scrubbed = re.sub(r'(?<![A-Za-z0-9_])[1-7][spdf](?![A-Za-z0-9_])\s*(?=电子|electron\b|orbital\b)',
                          'ORBITAL_LABEL ',scrubbed,flags=re.I)
        # Named core levels in a proposed complementary XPS measurement are
        # spectroscopy labels, not fitted energies, occupations or CN. Check
        # actual element names and allowed n/l/j labels; leave all following
        # numerical energies/assignments subject to the ordinary guard.
        if re.search(r'(?i)\bXPS\b|X射线光电子|photoelectron',text):
            def core_level(match):
                elements=match['elements'].split('/')
                n,l=int(match['n']),{'s':0,'p':1,'d':2,'f':3}[match['orbital']]
                j=int(match['j']) if match['j'] else None
                valid=all(e in CHEMICAL_SYMBOLS for e in elements) and n>l
                valid=valid and (j is None or j in {2*l+1,2*l-1} and j>0)
                return 'CORE_LEVEL_LABEL' if valid else match[0]
            scrubbed=re.sub(r'(?<![A-Za-z0-9_])(?P<elements>[A-Z][a-z]?(?:/[A-Z][a-z]?)*)\s*'
                r'(?P<n>[1-7])(?P<orbital>[spdf])(?:[_ ]?(?P<j>[1-9]\d?)/2)?(?![A-Za-z0-9_])',
                core_level,scrubbed)
        def valence_label(match):
            return 'OXIDATION_LABEL' if match[1] in CHEMICAL_SYMBOLS else match[0]
        scrubbed = re.sub(r'(?<![A-Za-z0-9_])([A-Z][a-z]?)(?:\([0-8]\)|[⁰¹²³⁴⁵⁶⁷⁸](?:[⁺⁻])?|[1-8][+−-])(?![A-Za-z0-9_])',valence_label,scrubbed)
    if claim and claim.level in {"context", "literature"}:
        for year in re.findall(r"\b(?:19|20)\d{2}\b", scrubbed):
            if any(year in str(bundle["items"][eid].get("content", "")) for eid in claim.evidence_ids):
                scrubbed = re.sub(r"\b" + year + r"\b", "SOURCE_YEAR", scrubbed)
    free = re.search(r"\d|[⁰¹²³⁴⁵⁶⁷⁸⁹₀₁₂₃₄₅₆₇₈₉]", scrubbed)
    if free:
        invented_ordinal=re.search(r'(?:命题|论点|声明)\s*[1-9]\d*',scrubbed)
        if invented_ordinal:
            raise ValueError('free numeric assertion near '+repr(invented_ordinal[0])
                +': this claim ordinal is not an exact supplied claim/issue identifier or a unique propN_/claimN_ alias. '
                +'Replace it with the actual relevant supplied identifier, or use qualitative wording without a count. '
                +'Never invent a Quantity for a report label. Supplied identifiers: '+repr(list(identifiers)[:24]))
        context = scrubbed[max(0, free.start()-25):free.end()+25]
        repair=(": qualitative review/summary has no quantities or source_quotes arrays; use exact native field names, or move numeric detail into a typed claim. Do not add {qN}/{sN} placeholders to a Review."
                if claim is None else ": use {qN} fitted fields or {sN} verbatim source quotations")
        raise ValueError("free numeric assertion near " + repr(context) + repair)
    quantity_name = r"(?:bond length|pair distance|coordination[ _]number|sigma(?:2|\^2|²)|σ(?:\^2|²)|(?<![A-Za-z0-9_])(?:CN|R)(?![A-Za-z0-9_])|键长|配位数)"
    written_number = (r"(?:\b(?:zero|one|two|three|four|five|six|seven|eight|nine|ten|eleven|twelve)\b|"
        r"[零一二三四五六七八九十百]+(?:点[零一二三四五六七八九]+)?"
        r"(?=$|[^A-Za-z\u4e00-\u9fff]|angstrom\b|Å|埃|eV\b|dimensionless\b|个|项|倍|配位))")
    assignment = r"(?:\s*(?:value|uncertainty|standard error|的值|不确定度|误差)?\s*(?:is|was|equals?|of|about|approximately|near|为|是|等于|约为|约|接近|达到|取值为|值为|=|:|：)?\s*)"
    if (re.search(quantity_name + assignment + written_number, scrubbed, re.I) or
            re.search(quantity_name + assignment + written_number, before_field_names, re.I) or
            re.search(quantity_name + r"[^;；。.!?\n]{0,24}" + written_number + r"\s*(?:angstrom|Å|埃|eV|dimensionless)\b", scrubbed, re.I)):
        raise ValueError("written numeric fit assertion requires a bound quantity")
    # An allowed metadata identifier is not permission to assign a spelled
    # number to it. Check before digit-bearing field names are masked.
    numeric_names = set(bundle.get('quantity_catalog', {})) | {n for n in field_names if re.search(r'\d',n)}
    numeric_names.update(name.rsplit('.',1)[-1] for name in numeric_names.copy())
    for name in numeric_names:
        if name.casefold() in before_field_names.casefold() and re.fullmatch(r'[A-Za-z_][A-Za-z0-9_.-]*',name):
            match=re.search(r'(?<![A-Za-z0-9_.])'+re.escape(name)+r'(?![A-Za-z0-9_.])'+assignment+written_number,
                            before_field_names,re.I)
            if match:
                raise ValueError('written numeric field assignment requires a bound quantity near '+repr(match[0]))
    supported_cn=any(meta['quantity']=='coordination_number' and meta['role']=='calibrated_amplitude_ratio'
        and meta['supported'] for meta in bundle.get('quantity_catalog',{}).values())
    if claim and claim.level in {'fitted','inferred'}:
        supported_cn=supported_cn and any(q.scope=='supported'
            and bundle['quantity_catalog'].get(q.field,{}).get('quantity')=='coordination_number' for q in claim.quantities)
    elif claim and claim.level in {'context','literature'}:
        # Source-grade information cannot contribute fitted field references;
        # it is rendered separately from current-sample measurements.
        supported_cn=True
    for clause in re.split(r"[;；。.!?\n]", text, flags=re.I):
        _audit_cn_measurement_scope(clause,allow_conditional_measurement=supported_cn)


def report_contract(schema=ScientificReport):
    if isinstance(schema,type) and issubclass(schema,Review):
        return ("\nOUTPUT CONTRACT " + REPORT_VERSION + ": Return only JSON matching the Review schema. "
            "Review every supplied claim and previous issue. report and issues[].description are qualitative audit prose. "
            "They have no quantities or source_quotes arrays: do not copy fitted numeric values or {qN}/{sN} templates into them. "
            "Use exact native field names for numerical details. Only an explicitly named k/R window upper/lower bound with a unit may be literal; the host checks exact equality to the native setting and unit. This is analysis metadata, never a measured distance. "
            "Instead identify the exact claim_id and catalog field requiring correction, and explain the qualification or scope problem. "
            "Use the exact issues[].issue_id as each finding label; do not invent extra labels such as M1 or m1 when they are not issue ids. "
            "Structured ids must be exact. A shortened prop/claim prefix in prose is allowed only when it uniquely identifies a supplied full claim_id. "
            "Source model names identify audit objects only when a validated supplied claim binds the source containing the name. "
            "Use bullets or sequential list ordinals for exposition. Lens headings are review categories, not sample measurements. "
            "Describe coverage as 'all supplied claims' instead of restating an unbound claim count. "
            "Do not invent numbers, infer independent CN, or claim a source was checked beyond the supplied evidence. "
            "Classify concerns with CRITICAL, MAJOR or MINOR in the structured severity field; an unresolved concern stays open. "
            "The host renders numerical evidence from validated claims; a qualitative review cannot overwrite fitted values.\n"
            + json.dumps(schema.model_json_schema(),ensure_ascii=False))
    return ("\nOUTPUT CONTRACT " + REPORT_VERSION + ": Return only JSON matching this schema. "
        + ("Keep the requested section headings in sections[].heading; each section contains graded claims. "
           if schema is ScientificReport else "The report field is qualitative prose; quantitative statements belong only in bound claim templates. ")
        + ("For Proposal, report should be a short qualitative summary such as 'Bound claims below are submitted for review.' "
           "Put detailed scientific explanations in claims, not a numeric Markdown report. {qN}/{sN} indices restart in EACH claim; "
           "they are forbidden in report, headings, and review descriptions, which have no binding arrays. " if schema is Proposal else "")
        +
        "This JSON contract supersedes prose output examples. Use quantities with evidence_id, full field and scope only; omit value and unit. "
        "Use {q0}, {q1}, etc. in claim.text to insert the corresponding host-rendered quantity. "
        "In EVERY claim, placeholder indices restart at zero and refer only to that claim's own arrays. "
        "A comparison that combines fitted {qN} fields with source {sN} passages uses level=inferred, both actual evidence_ids and explicit limitations; "
        "it is neither a pure fitted measurement nor a source-only literature/context claim. Preserve the binding arrays when changing the grade. "
        "Never continue indices from a previous claim or copy another claim's template without its bindings. "
        "Do not write fitted numbers or their uncertainties in free prose, headings or limitations. "
        "For a host warning use warning_refs with exact warning_catalog ids and include that warning's evidence_id. "
        "The host renders its exact text; do not retype its numeric assumptions, invent ids or turn a warning into a measurement. "
        "This includes numeric assumptions/thresholds such as assumed attenuation factors: refer to a catalog field if available, otherwise describe the limitation without copying its number. "
        "scope=supported requires quantity_catalog.supported=true; fitted grade requires supported references. "
        "Qualitative statements about validation status, model definitions or missing evidence use inferred grade with limitations; "
        "they are not fitted-grade claims when they contain no supported quantitative reference. "
        "Recorded k/R window bounds, kweight, fit_inputs.rbkg and n_paths_fit are catalog diagnostics, not structural measurements: "
        "bind each available field with diagnostic scope, inferred grade and limitations, or describe settings qualitatively. "
        "Do not invent counts for warnings, paths or failures that have no available catalog field. "
        "The evidence_id is the exact key in evidence.items, e.g. fit:<selected_fit_id>; it is NEVER a field path. "
        "Unsupported/proxy fields use scope=diagnostic, level=inferred and explicit limitations; they are not measured conclusions. "
        "Fixed CIF inputs use scope=reference and inferred grade. MS lengths are effective lengths, not pair distances. "
        "CN remains a conditional model/calibration quantity. When stating the denial use an explicit phrase such as 'CN is not an independent measurement'; unrelated negatives cannot qualify a positive measurement assertion. "
        "For unavailable CN copy the validated cn_limitation building block unchanged when relevant; the host retains this qualification even in a Chinese report. "
        "When CN is unsupported, do not call it measured even without the word independent. A supported bond/R-factor reference cannot authorize a CN measurement claim. "
        "A claim containing ANY diagnostic/reference quantity must have level=inferred and nonempty limitations, "
        "even if it also contains supported quantities. Prefer separate claims for fitted values and CIF references. "
        "For a supported bond field, the claim shape is {\"claim_id\":\"bond\",\"text\":\"Conditional bond length {q0}\","
        "\"level\":\"fitted\",\"evidence_ids\":[\"ACTUAL_FIT_EVIDENCE_ID\"],\"limitations\":[],"
        "\"quantities\":[{\"evidence_id\":\"ACTUAL_FIT_EVIDENCE_ID\",\"field\":\"EXACT_SUPPORTED_CATALOG_FIELD\",\"scope\":\"supported\"}]}. "
        "Replace both symbolic example identifiers with supplied evidence keys and catalog fields. "
        "For a CIF field, change level to inferred, scope to reference, and include the limitation 'Fixed CIF input, not fitted occupancy'. "
        "Keep claims concise. Do not duplicate large numeric catalogs or invent missing standard errors. "
        "Use a few concise claims per section, normally at most three, and only the fields needed for that conclusion. "
        "Do not copy the complete evidence bundle, all source spans or every warning into your JSON; the host retains these records. "
        "A source-defined motif name such as M-N4 is allowed only when this claim's evidence_ids include a supplied context/literature source containing that exact name. "
        "If no matching source is supplied, omit the motif; a model name must not be encoded as a numeric Quantity. "
        "The host appends the mandatory limitations; state each relevant qualification clearly once rather than paraphrasing every warning repeatedly. "
        "For context/literature numbers select source_quotes using evidence_id plus excerpt_id from source_excerpt_catalog and {s0}. "
        "The host renders the exact source span; do not transcribe, translate or approximate its numbers. "
        "Legacy literal excerpt remains allowed only if verbatim. "
        "Source quotations belong in context/literature claims or inferred claims with explicit limitations, never fitted-grade claims. "
        "do not use source numbers as current-sample measurements. Preserve mandatory limitations.\n"
        + json.dumps(schema.model_json_schema(), ensure_ascii=False))


def validate_scientific_report(report, bundle, identifiers=()):
    claims = [claim for section in report.sections for claim in section.claims]
    for section in report.sections:
        audit_report_references(section.heading, bundle,identifiers=identifiers)
    validate_claims(Proposal(report="Structured downstream report", claims=claims, addressed_issue_ids=[]), bundle,identifiers=identifiers)


def render_quantity(q, bundle):
    meta = bundle["quantity_catalog"][q.field]
    value = str(meta["value"]) + " " + meta["unit"]
    if meta["standard_error"] is not None:
        value += " ± " + str(meta["standard_error"]) + " " + meta["unit"] + " (conditional SE)"
    else:
        value += " (SE unavailable)" if meta["quantity"] and meta["role"] != "standard_error" else ""
    label = q.scope + "; " + meta["role"]
    return value + " [" + q.evidence_id + " | " + q.field + " | " + label + "]"


def render_claim(claim, bundle):
    text = re.sub(r"\{q(\d+)\}", lambda m: render_quantity(claim.quantities[int(m[1])], bundle), claim.text)
    text = re.sub(r"\{s(\d+)\}", lambda m: "“" + source_quote_text(claim.source_quotes[int(m[1])],bundle) + "” [" + claim.source_quotes[int(m[1])].evidence_id + "; source quote, not this sample]", text)
    lines = [text, "  Evidence grade: " + claim.level + "; sources: " + ", ".join(claim.evidence_ids)]
    for index, q in enumerate(claim.quantities):
        if not re.search(r"\{q" + str(index) + r"\}", claim.text):
            lines.append("  " + render_quantity(q, bundle))
        meta = bundle["quantity_catalog"][q.field]
        lines.extend("  Scope: " + value for value in meta["limitations"])
        if not meta["supported"]:
            lines.append("  Diagnostic only / unresolved for measured use: " + ", ".join(meta["reasons"]))
    for value in claim.limitations:
        value = re.sub(r"\{q(\d+)\}", lambda m: render_quantity(claim.quantities[int(m[1])], bundle), value)
        value = re.sub(r"\{s(\d+)\}", lambda m: "“" + source_quote_text(claim.source_quotes[int(m[1])],bundle) + "” [" + claim.source_quotes[int(m[1])].evidence_id + "; source quote, not this sample]", value)
        lines.append("  Limitation: " + value)
    warnings = warning_catalog(bundle)
    for reference in dict.fromkeys(claim.warning_refs):
        entry = warnings[reference]
        lines.append('  Limitation: ' + entry['text'] + ' [' + reference + '; ' + entry['evidence_id'] + ']')
    return "\n".join(lines)


def render_scientific_report(report, bundle, identifiers=()):
    validate_scientific_report(report, bundle,identifiers=identifiers)
    lines = []
    for section in report.sections:
        lines.append("## " + section.heading)
        lines.extend("- " + render_claim(claim, bundle) for claim in section.claims if not claim.withdrawn)
    return "\n\n".join(lines) + mandatory_appendix(bundle)
