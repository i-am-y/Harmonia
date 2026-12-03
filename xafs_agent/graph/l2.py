"""L2 Interpretation Expert node.

Single-LLM-call node (no loop). Consumes the L1 outputs — structured fit JSON
with provenance + the fitting agent's report + optionally recalled experience —
and produces the four-section interpretation.

Honesty short-circuit: with no accepted fit (rejected or never validated) the
node does NOT call the LLM at all; it returns a short "no trustworthy fit"
report. Interpreting a rejected fit would be fabrication-by-pipeline, so the
harness refuses before the model gets a chance.
"""

from __future__ import annotations

import logging
from typing import Any, Dict, Optional

from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage

from ..config import XafsConfig
from ..kb.query_builder import build_kb_query
from ..prompts.interp_expert import build_interp_system_prompt
from .state import XafsState
from .runtime import invoke_checked
from .evidence import (build_evidence, render_evidence, ScientificReport, report_contract,
                       validate_scientific_report, render_scientific_report)
from .quantity_catalog import build_quantity_catalog

logger = logging.getLogger(__name__)

_SHELL_COLS = ("backscatterer", "coordination_number", "bond_length_fit",
               "sigma2", "crystal_degeneracy")
_UNCERTAINTY_COLS = (
    "coordination_number_err_conditional", "coordination_number_err_calibration",
    "coordination_number_err", "coordination_number_parameter",
    "delta_R_err", "sigma2_err")


def format_fit_for_expert(fit_data: Dict[str, Any]) -> str:
    """Render the structured fit JSON into the compact block the L2 prompt sees.

    Numbers come straight from the fit output (no rounding by the harness —
    the model may quote them verbatim); provenance fields are echoed so the
    expert can audit the fitting report against them. When the fit shared
    sigma2/dR across shells of one backscatterer, that PARAMETERIZATION is
    called out — equal values are a fit constraint, not independent physics.
    """
    lines: list[str] = []
    if fit_data.get("fit_id"):
        lines.append(f"Selected validated fit_id: {fit_data['fit_id']}")
    all_paths = (fit_data.get("shells") or []) + (fit_data.get('multiple_scattering_paths') or [])
    shells = [s for s in all_paths if s.get("scattering_type", "single") == "single"]
    if shells:
        cols = _SHELL_COLS + (_UNCERTAINTY_COLS if any(
            "coordination_number_err_conditional" in s for s in shells) else ())
        lines.append("### Shells (from fit_exafs)")
        lines.append("| " + " | ".join(cols) + " |")
        lines.append("|" + "---|" * len(cols))
        for sh in shells:
            lines.append("| " + " | ".join(str(sh.get(c, "")) for c in cols) + " |")
        lines.append("The raw coordination_number column is an amplitude/CIF proxy, not an independent CN measurement; use the explicitly scoped quantity_summary instead.")
        if any(sh.get("sigma2_shared") for sh in shells):
            lines.append("")
            lines.append(
                "NOTE: sigma2 (and dR) are SHARED within each listed parameter_group "
                "in this fit — equal sigma2 values "
                "across shells are a fit parameterization, NOT independent "
                "evidence of uniform disorder."
            )
    ms = [s for s in all_paths if s.get("scattering_type") == "multiple"]
    if ms:
        lines += ["### Multiple scattering: effective lengths, NOT pair distances; no coordination number",
                  "| path | effective length (angstrom) | scale | sigma2 |", "|---|---|---|---|"]
        for p in ms:
            lines.append(f"| {p.get('path_file')} | {p.get('effective_path_length_fit')} | {p.get('path_scale')} | {p.get('sigma2')} |")
    model = fit_data.get("model_config")
    if model:
        lines.append(f"- Model grouping: {model['settings']['grouping']}; floated parameters: {model['n_variables']}")
    stats = fit_data.get("fit_statistics") or {}
    lines.append("### Statistics")
    lines.append(f"- r_factor: {stats.get('r_factor')}")
    if fit_data.get("amplitude_S02") is not None:
        label = 'Effective amplitude (not independent S0^2)' if fit_data.get('effective_amplitude') is not None else 'S0^2'
        lines.append(f"- {label}: {fit_data['amplitude_S02']} "
                     f"(method: {fit_data.get('s02_method', '?')})")
    if fit_data.get("delta_E0_eV") is not None:
        lines.append(f"- dE0: {fit_data['delta_E0_eV']} eV")
    q = fit_data.get("quotable_quantities") or []
    nq = fit_data.get("not_quotable_quantities") or []
    if q or nq:
        lines.append("### Provenance")
        lines.append(f"- quotable: {', '.join(q) or '(none)'}")
        lines.append(f"- NOT quotable: {', '.join(nq) or '(none)'}")
    if fit_data.get("foil_fit"):
        foil = fit_data["foil_fit"]
        lines.append(f"- Reference S0^2: {foil.get('s02')} +/- {foil.get('s02_err')}")
    if fit_data.get('calibration_workflow'):
        foil=fit_data['calibration_workflow']
        lines.append(f"- Host two-step calibration: paired foil fit={foil.get('standard_fit_id')}; "
            f"S0^2={foil.get('value')} +/- {foil.get('standard_error')}; "
            f"standard audit={foil.get('standard_gate')}; protocol={foil.get('protocol')}. "
            'CIF occupancies are fixed and experimental transferability remains provisional.')
    notes = (fit_data.get("uncertainty_notes") or []) + (
        fit_data.get("uncertainty_warnings") or []) + (
        (fit_data.get("validation") or {}).get("soft_warnings") or [])
    lines.extend(f"- {note}" for note in dict.fromkeys(notes))
    if "cn_calibration_covariance" in fit_data:
        lines.append("- Calibration-only N covariance (indices "
                     + str(fit_data.get("cn_calibration_covariance_shell_indices", "shell order"))
                     + ", NOT total covariance): "
                     + str(fit_data["cn_calibration_covariance"]))
    quantities=fit_data.get('quantity_summary') or {}
    if quantities:
        lines += ['### Quantity definitions and identifiability', quantities.get('note','')]
        calibration=quantities.get('calibration') or {}
        record=calibration.get('record') or {}
        lines.append(f"- Calibration status={calibration.get('status')}; ID={record.get('id')}; S0^2={record.get('value')} +/- {record.get('standard_error')}. {calibration.get('scope',calibration.get('reason',''))}")
        for group in quantities.get('groups',[]):
            cn=group['cn'];distance=group['distance']
            lines.append(f"- {group['ligand']} first sphere: CN status={cn['status']}; proxy={cn.get('proxy_value')}; conditional calibrated CN={cn.get('value')}; conditional SE={cn.get('standard_error')}")
            lines.append(f"- Component distances: {[c.get('value') for c in group['components']]}; CIF-weighted mean={distance.get('cif_weighted_mean')} +/- {distance.get('conditional_standard_error')} A. {distance['definition']} No reference agreement is implied.")
        design=(fit_data.get('model_review') or {}).get('disorder_identifiability')
        if design: lines.append(f'- Disorder identifiability: {design}')
    catalog = build_quantity_catalog(fit_data, (fit_data.get('validation') or {}).get('verdict'))
    if catalog:
        lines += ['### Host reporting qualification (conditional support, not independent accuracy)',
                  '| field | value | unit | conditional SE | role | reporting qualification |',
                  '|---|---|---|---|---|---|']
        for path, meta in catalog.items():
            scope = 'supported conditionally' if meta['supported'] else 'diagnostic / unresolved: ' + ', '.join(meta['reasons'])
            lines.append(f"| {path} | {meta['value']} | {meta['unit']} | {meta['standard_error'] if meta['standard_error'] is not None else 'unavailable'} | {meta['role']} | {scope} |")
    return "\n".join(lines)


class ExperienceProvider:
    """Protocol for memory injection (engine wires the real store here)."""

    def recall_block(self, domain: str, material_family: str,
                     query_text: str, top_k: int = 3,
                     stage: str = "interpret") -> str:
        """Return the rendered [EXPERIENCE] block (empty string when no hit).

        L2 consumes only ``interpret``-stage lessons — fitting lessons belong
        to the L1 loop, which already finished by the time this node runs.
        """
        return ""


class KnowledgeProvider:
    """Protocol for knowledge-base injection (engine wires the retriever).

    Retrieval happens here, at node time, because the query is built from the
    FIT RESULT (shells/composition) which only exists after L1 finished.
    """

    def retrieve_block(self, domain: str, query_text: str,
                       top_k: int = 4) -> str:
        """Return the rendered [LITERATURE EVIDENCE] block ('' on no hit)."""
        return ""


def create_interpretation_node(llm: Any, config: XafsConfig,
                               experience: Optional[ExperienceProvider] = None,
                               knowledge: Optional[KnowledgeProvider] = None):
    """Build the L2 node function (state -> dict with interpretation_report)."""

    system_prompt = build_interp_system_prompt(
        domain=config.domain, output_language=config.output_language,
    )
    from .report_scope import SCOPE_INSTRUCTION, render_scope
    prompt = ChatPromptTemplate.from_messages([
        SystemMessage(content=system_prompt + SCOPE_INSTRUCTION + report_contract()),
        ("human", "{task}"),
    ])
    experience = experience or ExperienceProvider()
    knowledge = knowledge or KnowledgeProvider()
    advanced = None
    if getattr(config, 'kb_mode', 'legacy') != 'legacy':
        from ..kb.advanced import AdvancedRag, RagOptions, BgeReranker
        advanced = AdvancedRag(knowledge, llm=llm, options=RagOptions(
            mode=config.kb_mode, context_tokens=config.kb_context_tokens),
            reranker=BgeReranker(config.kb_reranker_path or None))

    def _node(state: XafsState) -> dict:
        fit_data = state.get("exafs_fit_data")
        verdict = state.get("fit_verdict")
        report = state.get("exafs_report") or ""
        family = state.get("material_family") or ""
        material_context = state.get('material_context') or ''
        if state.get('experiment_context') or state.get('user_questions'):
            from ..kb.advanced import context_text
            material_context = context_text(material_context, state.get('experiment_context'),
                                            state.get('user_questions') or ())

        if fit_data is None or verdict == "reject":
            # Honesty short-circuit: never interpret a rejected/missing fit.
            return {
                "stage_status": {"L2": {"state": "skipped", "reason": "no_accepted_fit"}},
                "interpretation_report": (
                    "# Interpretation\n\n"
                    "**No accepted fit available** — interpretation skipped. "
                    f"Layer-1 gate verdict: {verdict or 'no validation'}.\n\n"
                    "Limitations: structural interpretation requires a fit "
                    "that passed the deterministic quality gate."
                ),
                "kb_evidence": "",
            }

        query_text = " ".join(
            [verdict or "", state.get("material_context") or ""]
        )
        retrieval_status = {}
        rag_trace = None
        try:
            exp_block = experience.recall_block(
                domain=config.domain, material_family=family,
                query_text=query_text, stage="interpret")
        except Exception as exc:
            exp_block = ""
            retrieval_status["memory"] = {"state": "failed", "error_type": type(exc).__name__}
        # KB pre-retrieval: the query is code-built from the fit result
        # (system + shells), never free-form model thinking.
        kb_query = build_kb_query(
            fit_data=fit_data,
            absorber=fit_data.get("absorber", ""),
            material_context=state.get("material_context") or "",
            material_family=family,
        )
        try:
            if advanced is None:
                kb_block = knowledge.retrieve_block(
                    domain=config.domain, query_text=kb_query, top_k=4)
            else:
                rag_trace = advanced.retrieve(fit_data, state.get('material_context') or '', family,
                    state.get('experiment_context'), '\n'.join(state.get('user_questions') or ()),
                    domain=config.domain)
                kb_block = rag_trace['context']
            if hasattr(knowledge, 'status'):
                kb_status = knowledge.status(initialize=False)
                expected_vector = config.kb_embedder.lower() == 'baai/bge-m3'
                degraded = bool(kb_status.get('index_error') or getattr(knowledge, 'query_error', None)
                                or (expected_vector and kb_status['backend'] != 'chroma'))
                retrieval_status['retrieval'] = dict(state='degraded' if degraded else 'ok',
                    result='hit' if kb_block else 'no_hit', backend=kb_status['backend'],
                    index_error=kb_status.get('index_error'), query_error=getattr(knowledge, 'query_error', None))
        except Exception as exc:
            kb_block = ""
            retrieval_status["retrieval"] = {"state": "failed", "error_type": type(exc).__name__}
        bundle = build_evidence(fit_data, verdict, material_context, kb_block)

        task_parts = [
            render_scope(state),
            render_evidence(bundle),
            "Interpret the EXAFS fit below.",
            "",
            f"### Gate verdict: {verdict}",
            "",
            format_fit_for_expert(fit_data),
            "",
            "### Fitting agent's attempt summary (may discuss other attempts; "
            "only the selected fit above is authoritative for numbers)",
            report,
        ]
        if exp_block:
            task_parts += ["", exp_block]
        if kb_block:
            task_parts += ["", kb_block]
        if material_context:
            task_parts += [
                "",
                "### Material context",
                material_context,
            ]
        task = "\n".join(task_parts)

        value, status = invoke_checked(llm, prompt.invoke({"task": task}), config.structured_retries,
                                      schema=ScientificReport,
                                      check=lambda r: validate_scientific_report(r, bundle))
        return {"interpretation_report": render_scientific_report(value, bundle) if value else None,
                "structured_reports": {"L2": value.model_dump() if value else None},
                "kb_evidence": kb_block, "evidence_bundle": bundle, "rag_trace": rag_trace,
                "material_context": material_context,
                "stage_status": {**retrieval_status, "L2": status}}

    return _node
