"""L4 application layer nodes — three parallel experts + PI assembly.

Static parallelization (LangGraph fan-out): the three nodes have no
dependency on each other and run in the same super-step after the L3
Synthesizer, then the PI assembles the final report. This contrasts
deliberately with L3's dynamic orchestration (conditional-edge loop).

    Mechanism Synthesizer ─┬─> SP-Correlator ─────┐
                           ├─> Material Optimizer ┼─> PI ─> END
                           └─> UQ ────────────────┘

Honesty short-circuit is inherited: the debate only reaches the Synthesizer
when a fit was accepted, so L4 never runs without upstream evidence.
"""

from __future__ import annotations

import logging
from typing import Any, Tuple

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage

from ..config import XafsConfig
from ..prompts.application import (
    build_optimizer_prompt,
    build_pi_prompt,
    build_sp_prompt,
    build_uq_prompt,
)
from .state import XafsState
from .l2 import format_fit_for_expert
from .evidence import (evidence_for, render_evidence, ScientificReport, report_contract,
                       validate_scientific_report, render_scientific_report,
                       validated_debate_reference_identifiers)
from .runtime import invoke_checked
from .report_scope import SCOPE_INSTRUCTION, render_scope, uncertainty_basis
import json

logger = logging.getLogger(__name__)


def _invoke(llm: Any, template: ChatPromptTemplate, task: str) -> str:
    prompt = template.invoke({"task": task})
    out = llm.invoke(prompt)
    return out.content if hasattr(out, "content") else str(out)


def create_l4_nodes(llm: Any, config: XafsConfig):
    """Build (sp_node, optimizer_node, uq_node, pi_node)."""
    lang = config.output_language.strip().lower()
    sp_template = ChatPromptTemplate.from_messages([
        SystemMessage(content=build_sp_prompt(lang) + SCOPE_INSTRUCTION + report_contract()), ("human", "{task}")])
    opt_template = ChatPromptTemplate.from_messages([
        SystemMessage(content=build_optimizer_prompt(lang) + SCOPE_INSTRUCTION + report_contract()), ("human", "{task}")])
    uq_template = ChatPromptTemplate.from_messages([
        SystemMessage(content=build_uq_prompt(lang) + SCOPE_INSTRUCTION + report_contract()), ("human", "{task}")])
    pi_template = ChatPromptTemplate.from_messages([
        SystemMessage(content=build_pi_prompt(lang) + SCOPE_INSTRUCTION + report_contract()), ("human", "{task}")])

    def _base_fields(state: XafsState) -> Tuple[str, str, str, str]:
        return (
            state.get("interpretation_report") or "",
            state.get("final_mechanism") or "",
            state.get("kb_evidence") or "",
            state.get("material_context") or "",
        )

    def _run(name: str, template: ChatPromptTemplate, task: str,
             field: str, state: XafsState) -> dict:
        bundle = evidence_for(state)
        identifiers=validated_debate_reference_identifiers(state.get('debate_state'),bundle,config.max_debate_rounds)
        if name == 'UQ':
            task = '[HOST UNCERTAINTY BASIS]\n' + json.dumps(uncertainty_basis(bundle, state.get('requested_quantities')), ensure_ascii=False) + '\n' + task
        task = render_scope(state) + '\n' + render_evidence(bundle) + "\nReview status: " + str(state.get("review_status")) + "\n" + task
        value, status = invoke_checked(llm, template.invoke({"task": task}), config.structured_retries,
                                      schema=ScientificReport,
                                      check=lambda r: validate_scientific_report(r, bundle,identifiers=identifiers))
        return {field: render_scientific_report(value, bundle,identifiers=identifiers) if value else None,
                "structured_reports": {name: value.model_dump() if value else None},
                "stage_status": {name: status}}

    def sp_node(state: XafsState) -> dict:
        interp, mechanism, literature, context = _base_fields(state)
        task = "\n\n".join([
            f"### Mechanism debate synthesis\n{mechanism or '(none)'}",
            f"### Layer-2 interpretation\n{interp or '(none)'}",
            f"### Literature evidence\n{literature or '(none)'}",
            f"### User material context\n{context or '(none)'}",
        ])
        return _run("SP", sp_template, task, "sp_report", state)

    def optimizer_node(state: XafsState) -> dict:
        interp, mechanism, literature, context = _base_fields(state)
        task = "\n\n".join([
            f"### Mechanism debate synthesis\n{mechanism or '(none)'}",
            f"### Layer-2 interpretation\n{interp or '(none)'}",
            f"### Literature evidence\n{literature or '(none)'}",
            f"### User material context\n{context or '(none)'}",
        ])
        return _run("Optimizer", opt_template, task, "optimizer_report", state)

    def uq_node(state: XafsState) -> dict:
        interp, mechanism, _literature, context = _base_fields(state)
        task = "\n\n".join([
            "### Selected fit and calculated uncertainties (authoritative)\n"
            + format_fit_for_expert(state.get("exafs_fit_data") or {}),
            f"### Mechanism debate synthesis\n{mechanism or '(none)'}",
            f"### Layer-2 interpretation\n{interp or '(none)'}",
            f"### User material context\n{context or '(none)'}",
        ])
        return _run("UQ", uq_template, task, "uq_report", state)

    def pi_node(state: XafsState) -> dict:
        task = "\n\n".join([
            "### Selected fit and calculated uncertainties (authoritative)\n"
            + format_fit_for_expert(state.get("exafs_fit_data") or {}),
            f"### Layer-2 interpretation\n{state.get('interpretation_report') or '(none)'}",
            f"### Layer-3 mechanism debate synthesis\n{state.get('final_mechanism') or '(none)'}",
            f"### SP fingerprint comparison\n{state.get('sp_report') or '(none)'}",
            f"### Optimization advice\n{state.get('optimizer_report') or '(none)'}",
            f"### Uncertainty budget\n{state.get('uq_report') or '(none)'}",
            f"### User material context\n{state.get('material_context') or '(none)'}",
        ])
        result = _run("PI", pi_template, task, "final_scientific_report", state)
        if result["final_scientific_report"]:
            result["final_scientific_report"] += "\n\n## 所选拟合参数核对表 / Selected fit record\n" + format_fit_for_expert(state.get("exafs_fit_data") or {})
        if result["final_scientific_report"] and (state.get("review_status") != "complete" or any(
                s.get("state") in {'failed', 'partial', 'degraded'} for s in state.get("stage_status", {}).values())):
            result["final_scientific_report"] = "## 部分完成 / Partial analysis\n\n" + result["final_scientific_report"]
        return result

    return sp_node, optimizer_node, uq_node, pi_node
