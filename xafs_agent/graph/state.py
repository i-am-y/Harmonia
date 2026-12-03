"""Graph state for the XAFS agent engine.

The engine graph wraps LangGraph's official ReAct agent as its L1 node, so the
state is MessagesState-based with typed slots that later layers (L2 expert,
L3 debate, L4 application) will populate.
"""

from __future__ import annotations

from typing import Annotated, Any, Dict, Optional

from langgraph.graph import MessagesState
from .runtime import merge_status


class XafsState(MessagesState):
    """Pipeline state: shared messages + typed per-layer outputs."""

    # --- Request context ---
    sample_id: str
    domain: str
    material_context: str
    material_family: Optional[str] = None   # from sample profile, when known
    experiment_context: Optional[dict] = None
    user_questions: list[str]
    rag_trace: Optional[dict] = None
    stage_status: Annotated[dict, merge_status]
    evidence_bundle: Optional[dict] = None
    structured_reports: Annotated[dict, merge_status]
    review_status: Optional[str] = None
    has_cif: bool
    fixed_tool_args: dict
    requested_quantities: list[str]
    l1_task_kind: str
    task_contract: dict
    imported_fit: Optional[dict]
    edge_data: Optional[dict]
    tool_execution_log: list
    l1_memory_run_id: str
    l1_memory: Optional[dict] = None

    # --- L1: fitting agent outputs ---
    exafs_report: Optional[str] = None
    exafs_fit_data: Optional[Dict[str, Any]] = None
    fit_verdict: Optional[str] = None
    llm_rounds: int = 0
    tool_calls_made: list = []

    # --- L2/L3/L4 layers ---
    interpretation_report: Optional[str] = None
    kb_evidence: Optional[str] = None        # L2's evidence block, reused by L3
    kb_evidence_archive: Optional[str] = None
    supplemental_cards: Optional[list] = None
    debate_state: Optional[Dict[str, Any]] = None  # L3 Proposer<->Challenger
    final_mechanism: Optional[str] = None
    sp_report: Optional[str] = None          # L4 structure-property correlator
    optimizer_report: Optional[str] = None   # L4 material optimizer
    uq_report: Optional[str] = None          # L4 uncertainty quantifier
    final_scientific_report: Optional[str] = None
