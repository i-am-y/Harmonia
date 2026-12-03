"""XafsEngine — the engine-style public API.

One ``analyze()`` call runs the pipeline (L1 fitting agent -> L2
interpretation expert in v0.2) and returns a pydantic :class:`AnalysisResult`.
Designed as a library seam for host software: synchronous, typed, no web, no
global state — construct an engine per configuration and call it.

Memory lifecycle (see blueprint §9): the engine owns the experience store.
Before L2 runs, recalled lessons are injected (only when a recall hits); after
a successful analysis the sample profile is updated and, when the run "had
lessons" (rejections/retries), the reviewer distills reusable lessons.
"""

from __future__ import annotations

import logging
import json
from dataclasses import asdict
from dataclasses import replace
from pathlib import Path
from typing import Any, Dict, Optional

from langchain_core.messages import HumanMessage

from .config import XafsConfig
from .graph.build import build_engine_graph
from .llm import LLMConfigError, create_chat_model
from .memory import ExperienceStore
from .memory.extract import run_review
from .types import AnalysisResult
from .tools.artifacts import analysis_run
from .tools.modeling import model_settings
from .graph.runtime import overall_status
from .operations.runtime import durable_analysis, CURRENT_RUN, invoke_graph
from .operations.concurrency import ResourceController
from .operations.model import ManagedModel
import threading

logger = logging.getLogger(__name__)


class XafsEngine:
    """XAFS analysis engine.

    Args:
        config: engine configuration (env-overridable); defaults to
            ``XafsConfig.from_env()``.
        model: optional injected chat model (tests / custom wiring). When
            None, the engine builds one from ``config`` on first use.
        l1_model: optional injected L1 chat model (hybrid deployment /
            tests). When None, the engine derives it from
            ``config.l1_endpoint_config()``; without a configured L1
            endpoint L1 shares ``model`` (single-model behaviour).
    """

    def __init__(self, config: Optional[XafsConfig] = None,
                 model: Optional[Any] = None,
                 l1_model: Optional[Any] = None, controller=None, knowledge=None):
        self.config = config or XafsConfig.from_env()
        self.config.validate_budgets()
        self._model = model
        self._l1_model = l1_model
        self._model_injected = model is not None
        self._l1_injected = l1_model is not None
        self._endpoint_key = self._l1_endpoint_key = None
        self._graph = None
        self._graph_key = None
        self._checkpointer = None
        self._analysis_lock = threading.Lock()
        self.controller = controller or ResourceController(self.config)
        self.memory: Optional[ExperienceStore] = None
        self.component_status = {'retrieval': {'state': 'disabled'}}
        if self.config.memory_enabled:
            try:
                self.memory = ExperienceStore(self.config.memory_dir)
            except Exception as exc:  # memory must never block analysis
                logger.warning("Memory store unavailable: %s", exc)
        # Knowledge base (RAG) — optional; a broken KB must never block.
        self.kb = knowledge
        if knowledge is not None:
            self.component_status['retrieval'] = {'state': 'ready'}
        if self.config.kb_dir and knowledge is None:
            try:
                from .kb import KnowledgeRetriever
                kb_path, index_path = self.config.resolved_kb_paths()
                self.kb = KnowledgeRetriever(
                    kb_path,
                    index_dir=index_path,
                    embedder_name=self.config.kb_embedder,
                )
                self.component_status['retrieval'] = self.kb.preflight()
                logger.info("Knowledge base wired: %s", kb_path)
            except Exception as exc:
                logger.warning("Knowledge base unavailable: %s", exc)
                self.component_status['retrieval'] = {'state': 'failed', 'reason': 'initialization',
                    'error_type': type(exc).__name__, 'configured_path': self.config.kb_dir,
                    'resolved_path': self.config.resolved_kb_paths()[0]}
                self.kb = None

    # ------------------------------------------------------------------
    # Internals
    # ------------------------------------------------------------------

    def _ensure_ready(self, domain: str, use_l1=True, task_spec=None):
        self.config.validate_budgets()
        endpoint_key = lambda c: (c.base_url, c.model, c.api_key_env, c.temperature, c.timeout_seconds, c.max_retries,
                                 c.max_output_tokens, c.thinking_mode)
        current = endpoint_key(self.config)
        if self._model is None or (not self._model_injected and current != self._endpoint_key):
            self._model = create_chat_model(self.config)
            self._endpoint_key = current
        l1_cfg = self.config.l1_endpoint_config()
        if use_l1 and l1_cfg is not None and (self._l1_model is None or
                (not self._l1_injected and endpoint_key(l1_cfg) != self._l1_endpoint_key)):
            self._l1_model = create_chat_model(l1_cfg)
            self._l1_endpoint_key = endpoint_key(l1_cfg)
        if l1_cfg is None and not self._l1_injected:
            self._l1_model = None
        # Prompts are assembled per domain at build time, so the graph is
        # cached per (model, l1_model, domain) — a per-call domain override
        # or a changed L1 endpoint rebuilds.
        key = (id(self._model), id(self._l1_model), domain, use_l1, json.dumps(asdict(self.config), sort_keys=True),
               tuple(task_spec.requested_quantities) if task_spec else None)
        if self._graph is None or self._graph_key != key:
            cfg = replace(self.config, domain=domain)
            if task_spec and cfg.fit_protocol != 'legacy':
                cfg = replace(cfg, scientific_options=dict(cfg.scientific_options,
                    requested_quantities=task_spec.requested_quantities))
            managed = ManagedModel(self._model, self.controller, self.config.model)
            managed_l1 = ManagedModel(self._l1_model, self.controller, l1_cfg.model if l1_cfg else 'injected-l1') if self._l1_model is not None else None
            self._graph = build_engine_graph(
                managed, cfg, experience=self.memory,
                knowledge=self.kb, l1_model=managed_l1 if use_l1 else None,
                checkpointer=self._checkpointer, controller=self.controller,
            )
            self._graph_key = key

    # ------------------------------------------------------------------
    # Public API
    # ------------------------------------------------------------------

    @durable_analysis
    def analyze(
        self,
        exafs_path: str,
        cif_path: Optional[str] = None,
        absorber: str = "",
        edge: str = "K",
        material_context: str = "",
        material_family: Optional[str] = None,
        sample_id: Optional[str] = None,
        domain: Optional[str] = None,
        energy_col: int = 0,
        mu_col: int = -1,
        mu_mode: str = "direct",
        foil_path: str = "",
        foil_cif_path: str = "",
        extra_fit_args: Optional[Dict[str, Any]] = None,
        data_kind: str = 'auto',
        energy_unit: str = 'auto',
        axis_policy: str = 'strict',
        fit_result_path: Optional[str] = None,
        requested_quantities: tuple[str, ...] | list[str] = ('bond_length',),
        min_fit_candidates: Optional[int] = None,
        l1_task_kind: str = 'cold',
        comparison_intent: Optional[str] = None,
        first_fit_args: Optional[Dict[str, Any]] = None,
        experiment_context: Optional[Dict[str, Any]] = None,
        user_questions: tuple[str, ...] | list[str] = (),
    ) -> AnalysisResult:
        """Run the pipeline on one XAFS spectrum.

        Args:
            exafs_path: spectrum file (.dat/.xdi/.txt), mu(E) or chi(k).
            cif_path: crystal structure for FEFF paths; None -> qualitative
                XANES path only (read_xas_edge).
            absorber: absorbing element (e.g. "Cu"); auto-inferred from the
                CIF when empty and a CIF is given.
            edge: absorption edge (K/L3/...).
            material_context: free-text material description.
            experiment_context: structured frontend sample/experiment input, with unknown
                values and simulation/provenance labels retained for downstream RAG.
            user_questions: explicit user questions for retrieval and interpretation.
            material_family: material-family tag (e.g. "metal_foil",
                "nife_ldh"); anchors memory recall and KB retrieval. When
                None, the sample profile's family is used.
            sample_id: sample label.
            domain: overrides the engine's domain for this call.
            energy_col / mu_col / mu_mode: file column layout passed to the
                fitting tools.
            foil_path / foil_cif_path: legacy-only automatic foil inputs.
                Scientific protocols use host-configured external calibration
                records and retain their provisional/reviewed eligibility.
                A two-step amplitude ratio is conditional on CIF and standard
                transferability; it is not an independent occupancy measurement.
            requested_quantities: quantities that the host and bound validators
                require; unsupported quantities remain unresolved.
            l1_task_kind / comparison_intent / min_fit_candidates: explicit
                visible task intent, comparison policy and bounded candidate count.
            first_fit_args: declared model/window requirements for the first
                actual fit only. extra_fit_args stays fixed across all attempts.

        Returns:
            AnalysisResult with stage states, canonical quantities, structured
                L2-L4 reports, task contract and durable provenance when enabled.

        Raises:
            LLMConfigError: no API key configured.
            FileNotFoundError / ValueError: bad inputs.
        """
        domain = domain or self.config.domain
        sample_id = sample_id or self.config.sample_id

        data_path = Path(exafs_path).expanduser().resolve()
        if not data_path.is_file():
            raise FileNotFoundError(f"EXAFS data file not found: {exafs_path}")

        has_cif = False
        if cif_path:
            cif_file = Path(cif_path).expanduser().resolve()
            if not cif_file.is_file():
                raise FileNotFoundError(f"CIF file not found: {cif_path}")
            has_cif = True

        if not absorber and has_cif:
            from .tools.exafs_tools import infer_absorber_from_cif

            absorber = infer_absorber_from_cif(str(cif_file))
            logger.info("Absorber inferred from CIF: %s", absorber)
        if not absorber:
            raise ValueError(
                "absorber is required when no CIF is provided "
                "(no-CIF path still needs the absorbing element)."
            )

        from .tools.exafs_tools import FitExafsInput
        from .science.l1_contract import FitInput
        extra = dict(extra_fit_args or {})
        fit_schema = FitExafsInput if self.config.fit_protocol == 'legacy' else FitInput
        unknown = set(extra) - set(fit_schema.model_fields)
        forbidden = set(extra) & {'exafs_path', 'cif_path', 'absorber', 'edge', 'energy_col', 'mu_col', 'mu_mode', 'foil_path', 'foil_cif_path'}
        if unknown or forbidden:
            raise ValueError('Unknown or duplicate fixed fit arguments: ' + ', '.join(sorted(unknown | forbidden)))
        if self.config.fit_protocol not in {'legacy', 'scientific-ss', 'scientific-ss-ms'}:
            raise ValueError('Unknown fit_protocol')
        if self.config.fit_protocol != 'legacy' and (foil_path or extra.get('s02_override')):
            raise ValueError('Scientific protocol does not allow automatic foil calibration or s02_override; '
                             'use externally reviewed scientific_options.fit_s02 for conditional amplitude ratios, or explicit legacy mode')
        if self.config.fit_protocol != 'legacy' and self.config.multiple_scattering_paths:
            raise ValueError('Named MS paths are legacy-only; use scientific-ss-ms contribution selection')
        if data_kind not in {'auto', 'mu', 'chi'} or energy_unit not in {'auto', 'eV', 'keV'}:
            raise ValueError('Invalid data_kind or energy_unit')
        if axis_policy not in {'strict', 'sort_merge'}:
            raise ValueError('Invalid axis_policy')
        imported_fit = None
        if fit_result_path:
            from .imports import load_external_fit
            imported_fit = load_external_fit(fit_result_path, data_path, str(cif_file) if has_cif else '', absorber, edge)
        if imported_fit is not None and l1_task_kind == 'comparison':
            raise ValueError('A single imported fit cannot satisfy a comparison task; compare multiple verified fits through compare_fits')
        fixed = dict(exafs_path=str(data_path), absorber=absorber, energy_col=energy_col, mu_col=mu_col, mu_mode=mu_mode)
        fixed_fit = dict(fixed, **extra, edge=edge, cif_path=str(cif_file) if has_cif else '')
        if self.config.fit_protocol == 'legacy':
            fixed_fit.update(foil_path=str(Path(foil_path).resolve()) if foil_path else '',
                foil_cif_path=str(Path(foil_cif_path).resolve()) if foil_cif_path else '')
        from .science.task_contract import build_task_spec, render_task
        task_spec = build_task_spec(requested_quantities=requested_quantities, kind=l1_task_kind,
            protocol=self.config.fit_protocol, has_cif=has_cif, fixed_fit_args=fixed_fit,
            first_fit_args=first_fit_args, comparison_intent=comparison_intent,
            max_fit_calls=self.config.max_fit_calls, min_fit_candidates=min_fit_candidates)
        if self.config.fit_protocol != 'legacy' and has_cif:
            from .science.model_catalog import resolve
            resolve(extra.get('model_id'), self.config.scientific_options, self.config.fit_protocol)
        self._ensure_ready(domain, use_l1=has_cif and imported_fit is None, task_spec=task_spec)

        # --- Build the task message (the model's job description) ---
        lines = [
            "XAFS fitting task:",
            f"- sample: {sample_id}",
            f"- domain: {domain}",
        ]
        if material_context:
            lines.append(f"- material context: {material_context}")
        lines += [
            f"- data file: {data_path}",
            f"- data columns: energy_col={energy_col}, mu_col={mu_col}, "
            f"mu_mode={mu_mode}",
        ]
        if has_cif:
            lines.append(f"- CIF structure file: {cif_file}")
            lines.append(
                f"- absorber: {absorber}, edge: {edge} — infer additional "
                "fit parameters (k/R windows, shells) yourself from the data "
                "and the FEFF path listing."
            )
        else:
            lines.append(
                f"- absorber: {absorber}, edge: {edge} — no CIF available: "
                "use read_xas_edge for a qualitative edge/XANES summary only; "
                "do NOT invent a quantitative fit."
            )
        if foil_path:
            foil_file = Path(foil_path)
            if not foil_file.is_file():
                raise FileNotFoundError(f"Foil data file not found: {foil_path}")
            lines.append(f"- reference foil (S0^2 calibration): {foil_file}")
            if foil_cif_path:
                foil_cif = Path(foil_cif_path)
                if not foil_cif.is_file():
                    raise FileNotFoundError(
                        f"Foil CIF not found: {foil_cif_path}")
                lines.append(f"- foil CIF: {foil_cif} (omit to use the "
                             "bundled metal CIF)")
            lines.append(
                "- workflow: run list_exafs_paths, then call fit_exafs with "
                "foil_path=... (and foil_cif_path=...) — it measures S0^2 "
                "from the foil (CN fixed by crystal degeneracy) and transfers "
                "it, so the SAMPLE coordination number becomes an "
                "independently fitted value with a real error bar. Report "
                "the calibrated S0^2 and the fitted N with its uncertainty."
            )
        lines.append(
            "Work through the tools: inspect paths first, fit within a "
            "sensible window, validate EVERY fit with validate_exafs_fit and "
            "obey the verdict, then write your report."
        )
        if extra:
            lines.append('Host-fixed fit arguments (do not change): ' + json.dumps(extra, ensure_ascii=False))
        lines.append(render_task(task_spec))

        # --- L1 memory preload: fit-stage lessons (empty block = no change) ---
        family = material_family or ""
        if self.memory is not None:
            try:
                profile = self.memory.get_sample_profile(sample_id)
                family = family or (profile or {}).get("material_family", "")
                exp_block = self.memory.recall_block(
                    domain=domain,
                    material_family=family,
                    query_text=f"{material_context} {absorber} {edge} "
                               f"{sample_id}",
                    stage="fit",
                )
                if exp_block:
                    lines += ["", exp_block]
            except Exception as exc:  # memory must never change the task
                logger.warning("Memory preload skipped: %s", exc)
        task_message = HumanMessage(content="\n".join(lines))

        # --- Run ---
        initial_state = {
            "messages": [task_message],
            "sample_id": sample_id,
            "domain": domain,
            "material_context": material_context,
            "material_family": family,
            "experiment_context": experiment_context,
            "user_questions": list(user_questions),
            "exafs_report": "",
            'has_cif': has_cif,
            'imported_fit': imported_fit,
            'stage_status': dict(self.component_status),
            'requested_quantities': task_spec.requested_quantities,
            'l1_task_kind': task_spec.kind,
            'task_contract': task_spec.model_dump(),
        }
        initial_state['fixed_tool_args'] = {
            'read_xas_edge': dict(fixed, **{k: extra[k] for k in ('i0_col','it_col') if k in extra}),
            'list_exafs_paths': dict(cif_path=str(cif_file), absorber=absorber, edge=edge) if has_cif else {},
            'fit_exafs': fixed_fit}
        if self.config.fit_protocol != 'legacy' and extra.get('model_id') is not None:
            initial_state['fixed_tool_args']['list_exafs_paths']['model_id'] = extra['model_id']
        from .science.reader import read_options
        session = CURRENT_RUN.get()
        with analysis_run(session.run_id if session else None, self.config.artifact_root) as run_id, model_settings(
                self.config.fit_grouping, self.config.shell_tolerance,
                self.config.multiple_scattering_paths), read_options(data_kind, energy_unit, axis_policy):
            initial_state['l1_memory_run_id'] = run_id
            state = invoke_graph(self._graph, initial_state, {'recursion_limit': max(50, self.config.max_debate_rounds*4+20)})

        verdict = state.get("fit_verdict")
        fit_data = state.get("exafs_fit_data")
        status = overall_status(state, has_cif)

        l1_cfg = self.config.l1_endpoint_config()
        from .imports import file_sha256
        from .memory.l1_archive import trace_messages
        result = AnalysisResult(
            run_id=run_id,
            selected_fit_id=fit_data.get("fit_id") if fit_data else None,
            stage_status=state.get("stage_status", {}),
            review_status=state.get("review_status"),
            evidence_bundle=state.get("evidence_bundle"),
            experiment_context=experiment_context,
            rag_trace=state.get('rag_trace'),
            edge_data=state.get('edge_data'),
            tool_execution_log=state.get('tool_execution_log', []),
            tool_trace=trace_messages(state.get('messages', [])),
            l1_memory=state.get('l1_memory'),
            input_provenance={'exafs_path': str(data_path), 'cif_path': str(cif_file) if has_cif else None,
                              'exafs_sha256': file_sha256(data_path),
                              'cif_sha256': file_sha256(cif_file) if has_cif else None,
                              'data_kind': data_kind, 'energy_unit': energy_unit,
                              'axis_policy': axis_policy,
                              'fit_protocol': self.config.fit_protocol,
                              'import': imported_fit.get('import_provenance') if imported_fit else None},
            debate_record=state.get("debate_state"),
            structured_reports=state.get("structured_reports") or {},
            task_contract=task_spec.model_dump(),
            sample_id=sample_id,
            domain=domain,
            model=self.config.model,
            l1_model=l1_cfg.model if l1_cfg is not None and has_cif and imported_fit is None else None,
            exafs_report=state.get("exafs_report") or "",
            exafs_fit_data=fit_data,
            fit_verdict=verdict,
            interpretation_report=state.get("interpretation_report"),
            final_mechanism=state.get("final_mechanism"),
            sp_report=state.get("sp_report"),
            optimizer_report=state.get("optimizer_report"),
            uq_report=state.get("uq_report"),
            final_scientific_report=state.get("final_scientific_report"),
            llm_rounds=state.get("llm_rounds", 0),
            tool_calls_made=state.get("tool_calls_made", []),
            status=status,
        )

        # --- Memory post-steps (never fail the analysis) ---
        if self.memory is not None:
            try:
                self.memory.update_sample_profile({
                    "sample_id": sample_id,
                    "domain": domain,
                    # Preserve the family (param > profile) instead of
                    # erasing it — a host-supplied tag survives the run.
                    "material_family": family,
                    "instrument_format": (
                        f"energy_col={energy_col},mu_col={mu_col},"
                        f"mode={mu_mode}"),
                    "absorber": absorber,
                    "edge": edge,
                    "last_verdict": verdict or "",
                })
                if self.config.memory_extract:
                    run_review(
                        model=ManagedModel(self._model, self.controller, self.config.model),
                        messages=state.get("messages", []),
                        store=self.memory,
                        sample_id=sample_id,
                        domain=domain,
                    )
            except Exception as exc:
                logger.warning("Memory post-step failed: %s", exc)

        return result

    def analyze_from_fit(self, fit_result_path: str, *, exafs_path: str, cif_path: str,
                         absorber: str, **kwargs) -> AnalysisResult:
        """Verify a full external fit against local inputs, rerun its gate and enter L2–L4."""
        return self.analyze(exafs_path=exafs_path, cif_path=cif_path, absorber=absorber,
                            fit_result_path=fit_result_path, **kwargs)
