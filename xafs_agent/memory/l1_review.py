"""Distill a bound retry into a pending card for future review."""
from __future__ import annotations

import sqlite3

from ..kb.audited_deepseek import atomic_json
from ..science.l1_contract import ACCEPTED
from .l1_archive import attempts_from_trace, pin_attempt
from .l1_experience import L1ExperienceStore, material_key, policy_id


def propose_lessons(folder, result, config, material):
    """Preserve the observed change and outcome without automatic approval."""
    attempts = [a for a in attempts_from_trace(result.tool_trace) if a.fit_id and a.verdict]
    material = material.strip()
    receipts = []
    if material and len(attempts) > 1:
        for previous, current in zip(attempts, attempts[1:]):
            changed = {k: v for k, v in current.settings().items() if previous.settings().get(k) != v}
            if previous.verdict != "reject" or current.verdict not in ACCEPTED or not changed:
                continue
            try:
                sources = [pin_attempt(folder / "L1_result.json", a.fit_id).as_dict() for a in (previous, current)]
                args = current.fit.get("fit_inputs") or current.fit_call["args"]
                setting = ", ".join(f"{k}={v}" for k, v in changed.items())
                store = L1ExperienceStore(config.memory_dir)
                card = {
                    "domain": result.domain, "material": " ".join(material.split()),
                    "material_keys": [material_key(material)], "absorber": args["absorber"], "edge": args["edge"],
                    "trigger": f"Rejected candidate revised with {setting}", "trigger_codes": ["reject"],
                    "applicability": f"Similar confirmed material, {args['absorber']} {args['edge']}, and same gate failure.",
                    "suggestion": f"Review a justified candidate with {setting} within the new run's allowed choices.",
                    "boundary": "Observed retry only. Verify structural relevance, fixed conditions and uncertainty on the new spectrum.",
                    "sources": sources, "policy": policy_id(config),
                }
                identifier = store.submit(f"retry-{previous.fit_id}-{current.fit_id}", card)
                receipts.append(dict(id=identifier, status="pending", source_fit_ids=[previous.fit_id, current.fit_id]))
            except (OSError, KeyError, ValueError, sqlite3.Error) as exc:
                receipts.append(dict(status="source_error", error_type=type(exc).__name__,
                                     source_fit_ids=[previous.fit_id, current.fit_id]))
    atomic_json(folder / "L1" / "memory" / "pending_review.json", {"proposals": receipts})
