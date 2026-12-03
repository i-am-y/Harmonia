"""Program-rendered request scope and uncertainty facts, with no inferred errors."""
import json

from .evidence import warning_catalog


SCOPE_INSTRUCTION = '''
TASK SCOPE: Answer only questions supported by the supplied selected fit and actual sample context.
A reference spectrum/CIF does not establish catalytic activity, a unique active site, oxidation state or mechanism.
L2 states qualified conditional quantities; L3 audits the scope of candidate inferences; application roles state
bounded comparisons, missing evidence and discriminating experiments. Evidence insufficiency must be explicit.
Do not invent a positive mechanism merely to fill a section. A scientific gap remains unresolved until the
claim is genuinely corrected/withdrawn or the required evidence is supplied. Completion labels never waive it.
Use warning_refs for native warnings and typed quantities for numbers. Missing errors remain unavailable.
Keep each independently reviewable conclusion in a short separate claim; preserve its qualification and source.
'''


def render_scope(state):
    return '[REQUEST SCOPE]\n' + json.dumps(dict(requested_quantities=state.get('requested_quantities') or [],
        user_questions=state.get('user_questions') or [], l1_task_kind=state.get('l1_task_kind'),
        rule='Report unsupported questions explicitly, without replacing them with easier positive conclusions'), ensure_ascii=False)


def uncertainty_basis(bundle, requested_quantities=()):
    requested = set(requested_quantities or ())
    rows = []
    for field, meta in bundle.get('quantity_catalog', {}).items():
        if meta.get('quantity') not in requested | {'bond_length', 'sigma2'}:
            continue
        if meta.get('role') in {'standard_error', 'reference_structure'}:
            continue
        rows.append(dict(evidence_id='fit:' + str(bundle.get('selected_fit_id')), field=field,
            value=meta['value'], unit=meta['unit'], conditional_standard_error=meta.get('standard_error'),
            supported=meta['supported'], role=meta['role'], reasons=meta['reasons'], limitations=meta['limitations']))
    return dict(schema_version='xafs-native-uncertainty-basis-v1', selected_fit_id=bundle.get('selected_fit_id'),
        requested_quantities=sorted(requested), native_quantity_rows=rows, warning_catalog=warning_catalog(bundle),
        rule='Only supplied conditional errors are listed. Do not infer numerical variances, independent structural accuracy or an unsupplied calibration. An unavailable error is not zero.')
