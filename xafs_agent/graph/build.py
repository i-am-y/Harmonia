"""LangGraph L1-L4 assembly with a bounded, auditable L1 tool executor.

The small L1 executor enforces host arguments and budgets before dispatch.
LangGraph owns inter-layer state, debate routing and parallel expert fan-out.
"""

from __future__ import annotations

from typing import Any, List, Optional

from langchain_core.messages import BaseMessage
from langgraph.graph import END, START, StateGraph

from ..config import XafsConfig
from ..memory.store import ExperienceStore
from ..prompts.fit_agent import (build_fit_agent_system_prompt,
                                 build_training_system_prompt)
from ..tools import EXAFS_TOOLS, TRAINING_TOOLS, LEGACY_TOOLS
from ..tools.recall_tool import make_recall_experience_tool
from .extract import extract_l1_outputs
from .l2 import (ExperienceProvider, KnowledgeProvider,
                 create_interpretation_node)
from .l3 import create_l3_nodes, route_after_l2, route_debate
from .l3_supplement import create_supplement_node
from .targeted import EvidencePolicy
from .l4 import create_l4_nodes
from .state import XafsState

def _react_agent(model: Any, system_prompt: str, tools: Optional[list] = None):
    from .fitting_loop import BoundedFittingAgent
    return BoundedFittingAgent(model, system_prompt, tools or EXAFS_TOOLS)


def build_engine_graph(model: Any, config: XafsConfig,
                       experience: Optional[ExperienceStore] = None,
                       knowledge: Optional[KnowledgeProvider] = None,
                       l1_model: Optional[Any] = None, checkpointer=None, controller=None):
    """Build and compile the engine graph:
    L1 fitting agent -> L2 interpreter -> L3 mechanism debate.

    ``l1_model`` replaces the chat model for the L1 fitting agent only
    (hybrid deployment: post-trained fitting model on L1, cloud model on
    L2-L4). None = L1 shares ``model`` and the graph is byte-identical to
    the single-model configuration.

    Legacy SFT fidelity contract (hybrid + explicit legacy only): the post-trained fitter is served
    the byte-locked training system prompt + the exact three training tools
    (no recall tool, no read_xas_edge — the trained model never saw them),
    regardless of the experience store. The cloud-model path keeps the
    domain-tuned prompt, and gains the ``recall_experience`` tool (with its
    prompt section) whenever an experience store is wired in. A knowledge
    provider (KB retriever) feeds L2 a [LITERATURE EVIDENCE] block built
    from the fit result; L3 reuses that block as the debate's literature
    universe. Without either, the graph is byte-identical to the
    no-memory/no-KB configuration. Scientific mode uses its versioned scientific prompt and tools.

    L2 is skipped only by its own honesty short-circuit (no accepted fit);
    L3 is then skipped too (nothing to debate) — the graph shape is fixed so
    every analysis gets the same treatment.
    """
    config.validate_budgets()
    if l1_model is not None:
        # Hybrid deployment: training configuration verbatim.
        system_prompt = build_training_system_prompt()
        tools = TRAINING_TOOLS
    else:
        with_recall = experience is not None
        system_prompt = build_fit_agent_system_prompt(
            domain=config.domain, output_language=config.output_language,
            with_recall_tool=with_recall,
        )
        tools = LEGACY_TOOLS
        if with_recall:
            tools = LEGACY_TOOLS + [
                make_recall_experience_tool(experience, config.domain)]
    if config.fit_protocol != 'legacy':
        from ..tools.scientific_tools import make_scientific_tools
        from ..science.l1_contract import build_interface
        tools = make_scientific_tools(config)
        system_prompt = build_interface(config.scientific_options, config.fit_protocol, runtime_feedback=True)['system_message']['content']
        if config.l1_memory_mode != 'baseline' and config.l1_memory_artifact_dir:
            from ..memory.l1_progressive import memory_tool
            tools.append(memory_tool())
    react_agent = _react_agent(l1_model or model, system_prompt, tools=tools)
    interp_node = create_interpretation_node(model, config,
                                             experience=experience,
                                             knowledge=knowledge)
    proposer_node, challenger_node, synthesizer_node = create_l3_nodes(
        model, config, knowledge)
    supplement_node = create_supplement_node(model, config, knowledge)
    evidence_policy = EvidencePolicy.from_config(config)
    sp_node, optimizer_node, uq_node, pi_node = create_l4_nodes(model, config)

    def _l1_fitting_node(state: XafsState) -> dict:
        if state.get('imported_fit') is not None:
            fit = state['imported_fit']
            verdict = fit['validation']['verdict']
            return dict(exafs_fit_data=fit if verdict in {'good', 'acceptable', 'caveat'} else None,
                        fit_verdict=verdict, exafs_report='Imported fit; revalidated locally. No new L1 inference.',
                        stage_status={'L1': {'state': 'ok', 'method': 'verified_import'}})
        prior_count = len(state.get("messages", []))
        try:
            agent = react_agent
            if state.get('has_cif') is False:
                from ..tools import read_xas_edge
                agent = _react_agent(model, 'Read the supplied spectrum using read_xas_edge. '
                                     'Give only a qualitative summary grounded in its result. Do not invent fit quantities.',
                                     tools=[read_xas_edge])
            out = agent.invoke(state, config={'recursion_limit': config.recursion_limit,
                'max_llm_rounds': config.max_llm_rounds, 'max_fit_calls': config.max_fit_calls,
                'max_tool_calls': config.max_tool_calls, 'structured_retries': config.structured_retries,
                'engine_config':config, 'controller':controller})
        except Exception as exc:
            return {"exafs_fit_data": None, "fit_verdict": None,
                    "stage_status": {"L1": {"state": "failed", "error_type": type(exc).__name__}}}
        full_messages: List[BaseMessage] = out["messages"]
        new_messages = full_messages[prior_count:]  # avoid reducer duplicates
        extracted = extract_l1_outputs(full_messages,
            require_contract=config.fit_protocol != 'legacy' and state.get('has_cif') is not False,
            requested_quantities=state.get('requested_quantities',('bond_length',)))
        if extracted.get('report_contract_errors'):
            out['l1_status'] = dict(state='failed', reason='report_contract',
                errors=extracted['report_contract_errors'])
        return {
            "stage_status": {"L1": out.get('l1_status', {"state": "ok"})},
            "edge_data": extracted.get('edge_data'),
            "tool_execution_log": out.get('tool_execution_log', []),
            "l1_memory": out.get("l1_memory"),
            "messages": new_messages,
            "exafs_report": extracted["exafs_report"],
            "exafs_fit_data": extracted["exafs_fit_data"],
            "fit_verdict": extracted["fit_verdict"],
            "llm_rounds": extracted["llm_rounds"],
            "tool_calls_made": extracted["tool_calls_made"],
        }

    graph = StateGraph(XafsState)
    graph.add_node("EXAFS Fitting Agent", _l1_fitting_node)
    if config.l1_only:
        graph.add_edge(START, "EXAFS Fitting Agent")
        graph.add_edge("EXAFS Fitting Agent", END)
        from ..operations.runtime import tracked_stage
        from langchain_core.runnables import RunnableLambda
        spec = graph.nodes['EXAFS Fitting Agent']
        spec.runnable = RunnableLambda(tracked_stage('EXAFS Fitting Agent', spec.runnable.invoke))
        return graph.compile(checkpointer=checkpointer)
    from .runtime import guarded_node
    graph.add_node("Interpretation Expert", guarded_node('L2', interp_node))
    graph.add_node("Mechanism Proposer", guarded_node('L3-proposer', proposer_node))
    graph.add_node("Mechanism Challenger", guarded_node('L3-challenger', challenger_node))
    graph.add_node("Mechanism Synthesizer", guarded_node('L3-synthesizer', synthesizer_node))
    graph.add_node("Targeted Evidence", guarded_node('L3-supplement', supplement_node))
    graph.add_node("SP-Correlator", guarded_node('SP', sp_node))
    graph.add_node("Material Optimizer", guarded_node('Optimizer', optimizer_node))
    graph.add_node("UQ", guarded_node('UQ', uq_node))
    graph.add_node("PI", guarded_node('PI', pi_node))
    graph.add_edge(START, "EXAFS Fitting Agent")
    graph.add_edge("EXAFS Fitting Agent", "Interpretation Expert")
    # Honesty short-circuit: no accepted fit -> skip debate + application.
    graph.add_conditional_edges(
        "Interpretation Expert", route_after_l2,
        {"Mechanism Proposer": "Mechanism Proposer", END: END})
    graph.add_conditional_edges(
        "Mechanism Proposer",
        lambda s: route_debate(s, config.max_debate_rounds, evidence_policy),
        {"Mechanism Challenger": "Mechanism Challenger",
         "Mechanism Synthesizer": "Mechanism Synthesizer"})
    graph.add_conditional_edges(
        "Mechanism Challenger",
        lambda s: route_debate(s, config.max_debate_rounds, evidence_policy),
        {"Mechanism Proposer": "Mechanism Proposer",
         "Targeted Evidence": "Targeted Evidence",
         "Mechanism Synthesizer": "Mechanism Synthesizer"})
    graph.add_edge("Targeted Evidence", "Mechanism Proposer")
    # L4: static parallel fan-out (three independent experts) -> PI.
    graph.add_edge("Mechanism Synthesizer", "SP-Correlator")
    graph.add_edge("Mechanism Synthesizer", "Material Optimizer")
    graph.add_edge("Mechanism Synthesizer", "UQ")
    graph.add_edge("SP-Correlator", "PI")
    graph.add_edge("Material Optimizer", "PI")
    graph.add_edge("UQ", "PI")
    graph.add_edge("PI", END)
    from ..operations.runtime import tracked_stage
    # Wrap node callables before compilation; LangGraph preserves run context in fan-out.
    for name, spec in graph.nodes.items():
        original = spec.runnable
        spec.runnable = __import__('langchain_core.runnables', fromlist=['RunnableLambda']).RunnableLambda(
            tracked_stage(name, original.invoke))
    return graph.compile(checkpointer=checkpointer)


def l1_system_prompt_for(config: XafsConfig) -> str:
    """Expose the assembled system prompt (tests lock fidelity against it)."""
    return build_fit_agent_system_prompt(
        domain=config.domain, output_language=config.output_language,
    )
