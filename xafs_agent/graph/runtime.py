"""Explicit node execution states; prose error messages never count as success."""
import json
from langchain_core.messages import HumanMessage, AIMessage, SystemMessage


class OutputLimitError(ValueError):
    """A provider-truncated response cannot certify a completed report."""


def merge_status(left, right):
    return {**(left or {}), **(right or {})}


def strict_json(text):
    def unique(pairs):
        obj = {}
        for key, value in pairs:
            if key in obj:
                raise ValueError('duplicate JSON field: ' + key)
            obj[key] = value
        return obj
    def invalid(value):
        raise ValueError('nonfinite JSON constant: ' + value)
    return json.loads(text, object_pairs_hook=unique, parse_constant=invalid)


def invoke_checked(llm, prompt, retries=1, schema=None, check=None):
    from .budgets import repair_budget
    from .repairs import prepare_repair
    retries = repair_budget(retries)
    last_error = None
    truncations = 0
    current_prompt = prompt
    repair_plan = None
    item_repairs = 0
    provider_status = None
    for attempt in range(retries + 1):
        text = None
        raw_record = None
        value = None
        merged_repair = False
        try:
            response = llm.invoke(current_prompt)
            text = response.content if hasattr(response, "content") else response
            finish=(getattr(response,'response_metadata',None) or {}).get('finish_reason')
            if finish in {'length','max_tokens','max_output_tokens'}:
                truncations+=1
                raise OutputLimitError('Provider stopped at the output-token limit; return a new shorter COMPLETE JSON, not a continuation of the truncated response.')
            if not isinstance(text, str) or not text.strip():
                raise ValueError("empty or non-text model response")
            value = text
            if schema is not None:
                raw = text.strip()
                if raw.startswith("```json\n") and raw.endswith("```"):
                    raw = raw[8:-3].strip()
                raw_record = strict_json(raw)
                if repair_plan is not None:
                    raw_record = repair_plan.merge(raw_record)
                    merged_repair = True
                    item_repairs += int(repair_plan.last_merge_scoped)
                value = schema.model_validate(raw_record)
            if check is not None:
                check(value)
            return value, {"state": "ok", "attempts": attempt + 1,
                           **({'item_repairs': item_repairs} if item_repairs else {}),
                           **({'output_truncations':truncations} if truncations else {})}
        except Exception as exc:
            last_error = exc
            provider_status = getattr(exc, 'status_code', None)
            if provider_status in {401, 402, 403}:
                break  # Authentication/balance/permission is not a format repair.
            candidate = value.model_dump() if hasattr(value, 'model_dump') else raw_record
            next_plan = prepare_repair(candidate, exc, schema) if repair_plan is None or merged_repair else None
            if next_plan is not None:
                repair_plan = next_plan
            if (hasattr(prompt, "to_messages") or isinstance(prompt, list)) and isinstance(exc, (ValueError, KeyError, IndexError, TypeError)):
                base = prompt.to_messages() if hasattr(prompt, 'to_messages') else list(prompt)
                repair_instruction = repair_plan.instruction() if repair_plan else ''
                if repair_instruction:
                    base = [SystemMessage(content=m.content + repair_instruction) if isinstance(m, SystemMessage) and isinstance(m.content, str)
                            else m for m in base]
                previous = [AIMessage(content=text)] if isinstance(text, str) and text.strip() and not isinstance(exc,OutputLimitError) else []
                compact = (" Generate a new concise JSON, normally at most three claims per requested section and a few references per claim. "
                    "The host retains the full fit table, evidence and mandatory warnings; do not duplicate them. "
                    "Do not continue or patch an unfinished tail. " if isinstance(exc,OutputLimitError) else '')
                current_prompt = base + previous + [HumanMessage(content=(
                    "The previous response failed validation (" + type(exc).__name__ +
                    "). Return a corrected response using the supplied schema and evidence only. "
                    "Validation detail: " + str(exc)[:4000]+compact+repair_instruction))]
    return None, {"state": "failed", "attempts": attempt + 1,
                  "error_type": type(last_error).__name__,
                  "error_message": ('Provider HTTP ' + str(provider_status)) if provider_status in {401, 402, 403} else str(last_error)[:800],
                  **({'provider_status': provider_status} if provider_status in {401, 402, 403} else {}),
                  **({'item_repairs': item_repairs} if item_repairs else {}),
                  **({'output_truncations':truncations} if truncations else {}),
                  "reason": "provider_unavailable" if provider_status in {401, 402, 403}
                  else "timeout" if isinstance(last_error, TimeoutError)
                  else "response_truncated" if isinstance(last_error,OutputLimitError)
                  else "invalid_response_or_execution_error"}


def overall_status(state, has_cif):
    if state.get("stage_status", {}).get("L1", {}).get("state") == "failed":
        return "partial" if state.get('exafs_fit_data') else "failed"
    if not state.get("exafs_fit_data"):
        if not has_cif and state.get('edge_data') and not any(s.get("state") in {'failed', 'partial', 'degraded'} for s in state.get("stage_status", {}).values()):
            return "qualitative"
        return "no_accepted_fit" if has_cif else "failed"
    stages = state.get("stage_status") or {}
    if any(s.get("state") in {'failed', 'partial', 'degraded'} for s in stages.values()):
        return "partial"
    if state.get("review_status") in {"incomplete", "unresolved"}:
        return "partial"
    required = {"L1", "L2", "L3-proposer", "L3-challenger", "L3-synthesizer", "SP", "Optimizer", "UQ", "PI"}
    return "ok" if all(stages.get(n, {}).get("state") == "ok" for n in required) else "partial"


def guarded_node(name, node):
    def run(state):
        try:
            return node(state)
        except Exception as exc:
            result = {'stage_status': {name: {'state': 'failed', 'reason': 'node_input_or_execution_error',
                                             'error_type': type(exc).__name__}}}
            if name.startswith('L3'):
                result['debate_state'] = dict(state.get('debate_state') or {}, execution_failed=True)
                result['review_status'] = 'incomplete'
            return result
    return run
