"""Public result types of the engine API (pydantic — software-integration seam)."""

from __future__ import annotations

from typing import Any, Dict, List, Optional

from pydantic import BaseModel, Field


class AnalysisResult(BaseModel):
    """The complete outcome of one ``analyze()`` call.

    Layer fields are filled in as the four-layer pipeline lands:
    L1 (fit) in v0.1, L2 (interpretation + RAG) and L3 (debate) / L4
    (application) in later milestones. Optional fields stay None until then,
    so host software can already render against the final shape.
    """

    sample_id: str
    run_id: Optional[str] = None
    selected_fit_id: Optional[str] = Field(
        default=None, description="Validated fit owning the selected parameters and artifacts")
    domain: str
    model: str
    l1_model: Optional[str] = Field(
        default=None,
        description="Model id the L1 fitting agent ran on (hybrid "
                    "deployment: post-trained fitter on L1, `model` on "
                    "L2-L4); None = L1 shared `model`",
    )

    # --- L1: EXAFS fitting agent ---
    exafs_report: str = Field(default="", description="Markdown report by the fitting agent")
    exafs_fit_data: Optional[Dict[str, Any]] = Field(
        default=None, description="Structured fit JSON (shells/statistics/provenance)"
    )
    fit_verdict: Optional[str] = Field(
        default=None, description="Final gate verdict of the accepted fit (good/acceptable/caveat/reject)"
    )

    # --- L2: interpretation expert (future) ---
    interpretation_report: Optional[str] = None

    # --- L3: debate (future) ---
    final_mechanism: Optional[str] = None

    # --- L4: application layer ---
    sp_report: Optional[str] = Field(
        default=None, description="Structure-property fingerprint comparison")
    optimizer_report: Optional[str] = Field(
        default=None, description="Material/experiment suggestions + next characterization")
    uq_report: Optional[str] = Field(
        default=None, description="Uncertainty quantification report")
    final_scientific_report: Optional[str] = None

    # --- Meta ---
    llm_rounds: int = Field(default=0, description="ReAct loop iterations used by the fitting agent")
    tool_calls_made: List[str] = Field(default_factory=list)
    status: str = Field(default="ok", description="ok | partial | failed | no_accepted_fit | qualitative")
    error: Optional[str] = None
    stage_status: Dict[str, Any] = Field(default_factory=dict)
    review_status: Optional[str] = None
    evidence_bundle: Optional[Dict[str, Any]] = None
    experiment_context: Optional[Dict[str, Any]] = None
    rag_trace: Optional[Dict[str, Any]] = None
    structured_reports: Dict[str, Any] = Field(default_factory=dict)
    task_contract: Dict[str, Any] = Field(default_factory=dict)
    edge_data: Optional[Dict[str, Any]] = None
    tool_execution_log: List[Dict[str, Any]] = Field(default_factory=list)
    tool_trace: List[Dict[str, Any]] = Field(default_factory=list)
    l1_memory: Optional[Dict[str, Any]] = None
    input_provenance: Dict[str, Any] = Field(default_factory=dict)
    debate_record: Optional[Dict[str, Any]] = None
    result_contract: Dict[str, Any] = Field(default_factory=dict)
    experiment_manifest: Dict[str, Any] = Field(default_factory=dict)
    runtime_metrics: Dict[str, Any] = Field(default_factory=dict)
