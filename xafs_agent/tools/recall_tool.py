"""``recall_experience`` tool for the L1 fitting agent (memory-as-tool).

When the gate rejects a fit, the agent can call this tool to ask whether a
past analysis already solved this failure mode, instead of re-deriving the
fix from scratch. The tool reads ONLY ``stage='fit'`` lessons — the stage that
belongs to the fitting loop.

Why a tool and not an injected block: the model decides WHEN to consult
memory (after a rejection), tool-calling is the behaviour pattern the SFT
loop already teaches, and a tool keeps the system prompt distribution stable.
Future re-training should include this tool in the curriculum (blueprint
§9.6, path B).
"""

from __future__ import annotations

import json
from typing import Dict, List, Optional

from langchain.tools import tool
from pydantic import BaseModel, Field

from ..memory.store import ExperienceStore


class RecallExperienceInput(BaseModel):
    reason: str = Field(
        description="The failure situation to look up, e.g. the gate verdict "
                    "and hard failures: 'reject: coordination number is not "
                    "positive'.")


def make_recall_experience_tool(store: Optional[ExperienceStore], domain: str):
    """Build the recall tool bound to one store + domain (closure factory)."""

    @tool("recall_experience", args_schema=RecallExperienceInput)
    def recall_experience(reason: str) -> str:
        """Check whether past analyses already solved this fitting failure.

        Call this AFTER a gate 'reject' and BEFORE re-fitting: past lessons
        may tell you the window/parameter change that fixes this exact
        failure mode. Returns matching lessons as JSON (empty list when
        nothing matches).
        """
        if store is None:
            return "[]"
        entries: List[Dict[str, str]] = store.recall(
            domain=domain,
            query_text=reason,
            top_k=3,
            stage="fit",
        )
        slim = [{
            "trigger": e.get("trigger", ""),
            "suggestion": e.get("suggestion", ""),
            "source_sample": e.get("source_sample", ""),
            "created_at": (e.get("created_at") or "")[:10],
            "outcome": e.get("outcome", "unverified"),
        } for e in entries]
        return json.dumps(slim, ensure_ascii=False)

    return recall_experience
