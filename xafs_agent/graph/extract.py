"""Post-agent normalization for the L1 fitting loop.

The bounded fitting executor owns the loop; this module only READS the resulting
message trail and extracts what later layers and the engine API need:

- the agent's final report (last assistant text),
- the accepted fit chain: fit_exafs results keyed by fit_id plus the gate
  verdicts returned by validate_exafs_fit for each,
- loop statistics (LLM rounds, tools actually called).

Policy for "the accepted fit": a fit counts as accepted only if a
validate_exafs_fit verdict of good/acceptable/caveat was returned for it
afterwards. Fits that were rejected or never validated are NOT surfaced as
``exafs_fit_data`` — a rejected fit must never feed downstream interpretation.
"""

from __future__ import annotations

import json
from typing import Any, Dict, List, Optional, Tuple

from langchain_core.messages import AIMessage, BaseMessage, ToolMessage

ACCEPTED_VERDICTS = frozenset({"good", "acceptable", "caveat"})


def _validation_target(call: dict, body: dict, fits: dict) -> Optional[str]:
    """Resolve validation through its call, never through message order.

    JSON fallback must match a result actually emitted by the fitting tool;
    a model-supplied fit_id alone cannot authenticate retyped fit numbers.
    """
    args = call.get("args") or {}
    requested = args.get("fit_id")
    target = requested
    if args.get("fit_json") and body.get("validation_source") != "cache":
        try:
            supplied = json.loads(args["fit_json"])
        except (ValueError, TypeError):
            return None
        if not isinstance(supplied, dict):
            return None
        payload = {k: v for k, v in supplied.items() if k != "fit_id"}
        matches = [fid for fid, fit in fits.items()
                   if {k: v for k, v in fit.items() if k != "fit_id"} == payload
                   and supplied.get("fit_id", fid) == fid]
        if len(matches) != 1:
            return None
        target = matches[0]
        if requested and requested != target:
            return None
    if not target or target not in fits:
        return None
    if body.get("fit_id") is not None and body["fit_id"] != target:
        return None
    return target


def _parse_tool_content(message: ToolMessage) -> Optional[dict]:
    try:
        parsed = json.loads(message.content)
    except (json.JSONDecodeError, TypeError):
        return None
    return parsed if isinstance(parsed, dict) else None


def extract_l1_outputs(messages: List[BaseMessage], require_contract=False, *, requested_quantities=('bond_length',)) -> Dict[str, Any]:
    """Normalize a ReAct message trail into L1 engine outputs.

    Returns a dict with keys: exafs_report, exafs_fit_data, fit_verdict,
    llm_rounds, tool_calls_made.
    """
    fits: Dict[str, dict] = {}          # fit_id -> fit result (tool content)
    observed_fits: Dict[str, dict] = {}
    verdicts: List[Tuple[str, str]] = []  # (fit_id, verdict) in order
    calls: Dict[str, dict] = {}
    validation_results: Dict[str, dict] = {}
    tool_calls_made: List[str] = []
    llm_rounds = 0

    report = ""
    edge_data = None
    for message in messages:
        if isinstance(message, AIMessage):
            llm_rounds += 1
            if getattr(message, "tool_calls", None):
                tool_calls_made.extend(tc.get("name", "?") for tc in message.tool_calls)
                calls.update({tc["id"]: tc for tc in message.tool_calls if tc.get("id")})
            elif message.content:
                report = str(message.content)  # last assistant text wins
        elif isinstance(message, ToolMessage):
            body = _parse_tool_content(message)
            if not body:
                continue
            call = calls.get(message.tool_call_id, {})
            if call.get('name') == 'read_xas_edge' and not body.get('error'):
                from ..science.integrity import finite
                if (finite(body.get('edge_energy_E0_eV')) and body['edge_energy_E0_eV'] > 0
                        and finite(body.get('edge_step')) and body['edge_step'] > 0):
                    edge_data = dict(body, tool_call_id=message.tool_call_id,
                                     source_inputs=call.get('args', {}))
            if call.get("name") == "fit_exafs" and body.get("fit_id"):
                fit_id = body["fit_id"]
                observed_fits[fit_id] = body
                if body.get("fit_ok") is True:
                    fits[fit_id] = body
            elif call.get("name") == "validate_exafs_fit" and "verdict" in body:
                target = _validation_target(call, body, observed_fits)
                if target is not None:
                    verdicts.append((target, body["verdict"]))
                    validation_results[target] = body

    # The accepted fit = the FIRST fit (in validation order) that passed the
    # gate (an explicit accepted verdict). Its verdict is the verdict the pipeline
    # reports — NOT the last verdict of the whole trail. Otherwise a rejected
    # LATER attempt (e.g. an outer shell the agent tried after a good first-
    # shell fit) would override an earlier accepted fit and short-circuit all
    # downstream interpretation.
    final_verdict: Optional[str] = None
    accepted_fit: Optional[dict] = None
    if verdicts:
        verdict_by_fit: Dict[str, str] = {}
        for fit_id, verdict in verdicts:
            verdict_by_fit[fit_id] = verdict
        for fit_id, verdict in verdict_by_fit.items():
            if verdict in ACCEPTED_VERDICTS:
                fit = fits.get(fit_id)
                if fit is not None:
                    accepted_fit = dict(fit, validation=validation_results[fit_id])
                    final_verdict = verdict
                    break
        if accepted_fit is None:
            final_verdict = verdicts[-1][1]  # all rejected -> last verdict

    if require_contract:
        from ..science.l1_contract import review_final
        structured,errors,diagnostics = review_final(report,list(observed_fits.values()),validation_results,requested_quantities=requested_quantities)
        if errors:
            accepted_fit, final_verdict = None, 'reject'
        else:
            report = json.dumps(structured,ensure_ascii=False,allow_nan=False)
            fid = structured['adopted_fit_id']
            accepted_fit = dict(fits[fid], validation=validation_results[fid]) if fid else None
            final_verdict = validation_results[fid]['verdict'] if fid else None
    else:
        errors = []
        diagnostics = []
    return {
        'report_contract_errors': errors,
        'report_contract_diagnostics': diagnostics,
        'edge_data': edge_data,
        "selected_fit_id": accepted_fit.get("fit_id") if accepted_fit else None,
        "exafs_report": report,
        "exafs_fit_data": accepted_fit,
        "fit_verdict": final_verdict,
        "llm_rounds": llm_rounds,
        "tool_calls_made": tool_calls_made,
    }
