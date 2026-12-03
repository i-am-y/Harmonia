"""Post-analysis reviewer: turns a run's struggles into reusable lessons.

Design (blueprint §9.4): the reviewer only runs when the run "had lessons" —
a gate rejection happened, or the fit loop needed multiple attempts. A
first-try success teaches nothing and spends no tokens.

Pipeline:
1. ``parse_attempts(messages)`` — pure, rule-based: walk the message trail and
   reconstruct each fit attempt (tool args, verdict, hard failures).
2. ``should_review(attempts)`` — lessons present?
3. ``review_attempts(model, ...)`` — ONE small LLM call (budget ~200 output
   tokens) that turns attempts into candidate lessons (JSON).
4. Store via ExperienceStore.add_experience (dedupe/supersede handled there).

Isolation: every failure is caught and logged — the reviewer must never break
the analysis that just succeeded.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Dict, List, Optional

from langchain_core.messages import BaseMessage, SystemMessage, HumanMessage

from .store import ExperienceEntry, ExperienceStore

logger = logging.getLogger(__name__)

_REVIEW_SYSTEM = (
    "You distill lessons from EXAFS fitting attempts for reuse by future "
    "analyses. You receive a compact record of fit attempts (parameters, gate "
    "verdicts, failure reasons). Output ONLY JSON: a list of objects with "
    "keys 'trigger' (the situation, e.g. 'reject: negative coordination "
    "number with high rmin'), 'suggestion' (concrete actionable advice, one "
    "sentence), 'material_family' ('' if unknown). At most 3 lessons; empty "
    "list if nothing is reusable. No prose outside the JSON."
)


def parse_attempts(messages: List[BaseMessage]) -> List[Dict[str, Any]]:
    """Reconstruct fit attempts from the ReAct message trail (pure function).

    Validation is joined through tool_call_id and fit_id, including interleaved
    responses. Unknown or conflicting targets never annotate the latest attempt.

    Returns a list of dicts: {fit_id, args, verdict, issues} where ``issues``
    are the hard failures reported by the gate for a rejected attempt.
    """
    attempts: List[Dict[str, Any]] = []
    pending: Dict[str, Dict[str, Any]] = {}   # tool_call_id -> attempt
    calls, fits, by_fit = {}, {}, {}
    for message in messages:
        if getattr(message, "tool_calls", None):
            for tc in message.tool_calls:
                calls[tc.get('id', '')] = tc
                if tc.get("name") == "fit_exafs":
                    attempt = {"fit_id": None, "args": tc.get("args", {}),
                               "verdict": None, "issues": []}
                    pending[tc.get("id", "")] = attempt
                    attempts.append(attempt)
        elif getattr(message, "tool_call_id", None):
            body_text = getattr(message, "content", "")
            try:
                body = json.loads(body_text)
            except (json.JSONDecodeError, TypeError):
                continue
            if not isinstance(body, dict):
                continue
            call = calls.get(message.tool_call_id, {})
            attempt = pending.pop(message.tool_call_id, None)
            if call.get('name') == 'validate_exafs_fit':
                from ..graph.extract import _validation_target
                target = _validation_target(call, body, fits)
                attempt = by_fit.get(target)
            if attempt is None:
                continue
            if "fit_id" in body and attempt["fit_id"] is None:
                attempt["fit_id"] = body.get("fit_id")
                if body.get('fit_id'):
                    fits[body['fit_id']] = body
                    by_fit[body['fit_id']] = attempt
            if "verdict" in body:
                attempt["verdict"] = body.get("verdict")
                attempt["issues"] = list(body.get("hard_failures") or [])[:6]
    return attempts


def should_review(attempts: List[Dict[str, Any]]) -> bool:
    """Lessons exist when something was rejected or the loop needed retries."""
    rejected = any(a.get("verdict") == "reject" for a in attempts)
    multi_attempt = len(attempts) >= 2
    return rejected or multi_attempt


def review_attempts(model: Any, attempts: List[Dict[str, Any]],
                    sample_id: str, domain: str,
                    output_tokens: int = 200) -> List[Dict[str, str]]:
    """One small LLM call turning attempts into candidate lessons (JSON)."""
    compact = []
    for i, a in enumerate(attempts, 1):
        args = {k: v for k, v in (a.get("args") or {}).items()
                if k in ("rmin", "rmax", "kmin", "kmax", "kweight",
                         "absorber", "edge", "s02_override")}
        compact.append({"attempt": i, "params": args,
                        "verdict": a.get("verdict"),
                        "issues": a.get("issues", [])})
    user = (
        f"sample={sample_id} domain={domain}\n"
        f"attempts={json.dumps(compact, ensure_ascii=False)}"
    )
    response = model.invoke(
        [SystemMessage(content=_REVIEW_SYSTEM),
         HumanMessage(content=user)],
        max_tokens=output_tokens,
    )
    text = response.content if hasattr(response, "content") else str(response)
    text = text.strip()
    if text.startswith("```"):
        text = text.strip("`")
        if text.startswith("json"):
            text = text[4:]
    parsed = json.loads(text)
    if not isinstance(parsed, list):
        raise ValueError(f"reviewer returned non-list JSON: {parsed!r}")
    return [p for p in parsed if isinstance(p, dict) and p.get("trigger")
            and p.get("suggestion")]


def run_review(model: Any, messages: List[BaseMessage], store: ExperienceStore,
               sample_id: str, domain: str) -> int:
    """Full reviewer pipeline; never raises. Returns lessons written (0-3)."""
    try:
        attempts = parse_attempts(messages)
        if not should_review(attempts):
            return 0
        lessons = review_attempts(model, attempts, sample_id, domain)
        written = 0
        for lesson in lessons:
            from ..operations.runtime import CURRENT_RUN
            session = CURRENT_RUN.get()
            entry = ExperienceEntry(
                domain=domain,
                material_family=lesson.get("material_family", ""),
                stage="fit",           # lessons distilled from the L1 loop
                trigger=lesson["trigger"],
                suggestion=lesson["suggestion"],
                source_sample=sample_id,
                outcome="unverified",
                review_status='pending', source_run=session.run_id if session else '',
            )
            if store.add_experience(entry):
                written += 1
        if written:
            logger.info("Reviewer stored %d lesson(s) from sample %s",
                        written, sample_id)
        return written
    except Exception as exc:  # reviewer must never break the analysis
        logger.warning("Memory review skipped for %s: %s", sample_id, exc)
        return 0
