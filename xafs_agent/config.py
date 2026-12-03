"""Engine configuration — dataclass + env overrides.

Every deployment-varying knob lives here (single source). Environment
variables use the ``XAFS_AGENT_*`` prefix so the engine can be embedded into
host software without code changes: point ``XAFS_AGENT_BASE_URL`` +
``XAFS_AGENT_MODEL`` at the post-trained model's OpenAI-compatible endpoint.
"""

from __future__ import annotations

import os
import json
from pathlib import Path
from dataclasses import dataclass, field, replace
from typing import Optional

_ENV_PREFIX = "XAFS_AGENT_"


def _env(name: str, default: str = "") -> str:
    return os.environ.get(_ENV_PREFIX + name, default)


@dataclass
class XafsConfig:
    """Runtime configuration of the XAFS agent engine."""

    # --- LLM endpoint (OpenAI-compatible) ---
    base_url: str = "https://api.deepseek.com/v1"
    # Record an explicit hosted model id. Price and immutable weight revision
    # are not inferred from aliases or from old local verification.
    model: str = "deepseek-v4-flash"
    api_key_env: str = "DEEPSEEK_API_KEY"   # env var NAME that holds the key
    temperature: float = 0.0                # post-trained agents usually want 0
    timeout_seconds: float = 300.0
    max_retries: int = 2
    max_output_tokens: Optional[int] = None  # unset preserves provider default
    thinking_mode: str = ""  # explicit provider option: enabled/disabled

    # --- Hybrid deployment: dedicated L1 endpoint (post-trained fitter) ---
    # All empty = L1 shares the global endpoint above. When any field is set,
    # the engine builds a SECOND chat model from these overrides: the L1
    # fitting agent runs on it (e.g. the post-trained model behind a vLLM
    # endpoint) while L2-L4 keep the global model. Each set field overrides
    # its global counterpart; unset fields inherit, so a vLLM that only
    # differs in base_url + model id needs just those two env vars.
    l1_base_url: str = ""
    l1_model: str = ""
    l1_api_key_env: str = ""

    # --- Agent behaviour ---
    domain: str = "electrocatalysis"        # research domain context
    output_language: str = "zh"
    recursion_limit: int = 50               # LangGraph total-step cap
    max_llm_rounds: int = 12                # ReAct loop safety (per agent call)
    max_fit_calls: int = 3
    max_tool_calls: int = 30
    max_debate_rounds: int = 3              # L3 debate: turns per role
                                            # (round = Proposer + Challenger)
    l3_supplement_enabled: bool = True
    l3_supplement_batches: int = 2
    l3_supplement_queries: int = 3
    l3_supplement_lane_k: int = 10
    l3_supplement_pool_k: int = 30
    l3_supplement_new_k: int = 5

    # --- Analysis defaults ---
    sample_id: str = "XAFS-01"
    fit_protocol: str = "scientific-ss"
    scientific_options: dict = field(default_factory=dict)
    fit_grouping: str = "element"
    shell_tolerance: float = 0.05
    multiple_scattering_paths: tuple[str, ...] = ()
    # Two bounded repairs are needed in practice because a response can fix one
    # schema violation while exposing another deterministic evidence error.
    structured_retries: int = 2

    # --- Memory (experience notebook + sample profiles) ---
    memory_dir: str = "~/.xafs_agent/memory"
    memory_enabled: bool = True          # recall/injection + profile writing
    l1_memory_mode: str = "baseline"     # baseline | short | direct | progressive
    l1_memory_artifact_dir: str = ""    # run-scoped owner supplied by the workbench
    memory_extract: bool = True          # post-analysis reviewer (LLM, only
                                         # fires when the run "had lessons")

    # --- Knowledge base (RAG, optional) ---
    kb_dir: str = ""                     # KB root dir; empty = RAG disabled
    kb_index_dir: str = "~/.xafs_agent/kb_index"   # vector index cache dir
    kb_embedder: str = "BAAI/bge-m3"     # embedding model (pluggable)
    kb_mode: str = "legacy"             # opt-in: single / expanded / reranked
    kb_context_tokens: int = 8000        # BGE-tokenizer evidence budget in opt-in modes
    kb_reranker_path: str = ""           # optional pinned local BGE reranker snapshot
    project_root: str = field(default_factory=lambda: str(Path(__file__).resolve().parents[1]))

    # Library callers opt in; standard environment-driven CLI enables durability.
    durable_runs: bool = False
    runtime_dir: str = "~/.xafs_agent/runtime"
    artifact_root: str = ""  # empty preserves spectrum-adjacent .xafs_runs
    active_samples: int = 2
    llm_concurrency: int = 3
    llm_requests_per_minute: int = 0  # configure to match the provider account
    fit_processes: int = 2
    fit_timeout_seconds: float = 600.0
    numerical_threads: int = 1
    isolate_fits: bool = False
    l1_only: bool = False  # Host workbench runs its source-bound RAG/report after L1.

    def __post_init__(self):
        self.validate_budgets()

    def validate_budgets(self):
        from .graph.budgets import repair_budget, positive_budget
        repair_budget(self.structured_retries)
        for name in ('max_llm_rounds', 'max_fit_calls', 'max_tool_calls'):
            positive_budget(getattr(self, name), name)
        if self.max_output_tokens is not None:
            positive_budget(self.max_output_tokens, 'max_output_tokens')
        if self.thinking_mode not in ('', 'enabled', 'disabled'):
            raise ValueError('thinking_mode must be empty, enabled or disabled')
        if self.l1_memory_mode not in ("baseline", "short", "direct", "progressive"):
            raise ValueError("Invalid L1 memory mode")
        if self.kb_mode not in ('legacy', 'single', 'expanded', 'reranked'):
            raise ValueError('kb_mode must be legacy, single, expanded or reranked')
        if type(self.kb_context_tokens) is not int or self.kb_context_tokens < 256:
            raise ValueError('kb_context_tokens must be an integer >=256')
        if self.kb_mode in ('expanded', 'reranked') and self.model != 'deepseek-v4-flash':
            raise ValueError('Expanded Top15 RAG requires the configured deepseek-v4-flash model')
        from .graph.targeted import EvidencePolicy
        EvidencePolicy.from_config(self)

    def resolved_kb_paths(self):
        base = Path(self.project_root).expanduser().resolve()
        def resolve(value):
            path = Path(value).expanduser()
            return str((path if path.is_absolute() else base / path).resolve())
        return (resolve(self.kb_dir) if self.kb_dir else '', resolve(self.kb_index_dir))

    @classmethod
    def from_env(cls) -> "XafsConfig":
        cfg = cls()
        cfg.durable_runs = _env('DURABLE_RUNS', 'true').lower() in ('1','true','yes','on')
        cfg.isolate_fits = _env('ISOLATE_FITS', 'true').lower() in ('1','true','yes','on')
        for name in ('runtime_dir','artifact_root'):
            if _env(name.upper()): setattr(cfg,name,_env(name.upper()))
        for name in ('active_samples','llm_concurrency','llm_requests_per_minute','fit_processes','numerical_threads'):
            if _env(name.upper()): setattr(cfg,name,int(_env(name.upper())))
        if _env('FIT_TIMEOUT_SECONDS'): cfg.fit_timeout_seconds = float(_env('FIT_TIMEOUT_SECONDS'))
        if _env('L3_SUPPLEMENT_ENABLED'):
            cfg.l3_supplement_enabled = _env('L3_SUPPLEMENT_ENABLED').lower() in ('1','true','yes','on')
        for name in ('l3_supplement_batches','l3_supplement_queries','l3_supplement_lane_k',
                     'l3_supplement_pool_k','l3_supplement_new_k'):
            if _env(name.upper()): setattr(cfg,name,int(_env(name.upper())))
        if _env('FIT_PROTOCOL'):
            cfg.fit_protocol = _env('FIT_PROTOCOL')
        if _env('SCIENTIFIC_OPTIONS'):
            cfg.scientific_options = json.loads(_env('SCIENTIFIC_OPTIONS'))
            if not isinstance(cfg.scientific_options, dict):
                raise ValueError('SCIENTIFIC_OPTIONS must be a JSON object')
        for name, attr in [('MAX_FIT_CALLS', 'max_fit_calls'), ('MAX_TOOL_CALLS', 'max_tool_calls')]:
            if _env(name):
                setattr(cfg, attr, int(_env(name)))
        if _env("BASE_URL"):
            cfg.base_url = _env("BASE_URL")
        if _env("MODEL"):
            cfg.model = _env("MODEL")
        if _env('MAX_OUTPUT_TOKENS'):
            cfg.max_output_tokens = int(_env('MAX_OUTPUT_TOKENS'))
        if _env('THINKING_MODE'):
            cfg.thinking_mode = _env('THINKING_MODE')
        if _env("API_KEY_ENV"):
            cfg.api_key_env = _env("API_KEY_ENV")
        if _env("L1_BASE_URL"):
            cfg.l1_base_url = _env("L1_BASE_URL")
        if _env("L1_MODEL"):
            cfg.l1_model = _env("L1_MODEL")
        if _env("L1_API_KEY_ENV"):
            cfg.l1_api_key_env = _env("L1_API_KEY_ENV")
        if _env("DOMAIN"):
            cfg.domain = _env("DOMAIN")
        if _env("OUTPUT_LANGUAGE"):
            cfg.output_language = _env("OUTPUT_LANGUAGE")
        if _env("RECURSION_LIMIT"):
            cfg.recursion_limit = int(_env("RECURSION_LIMIT"))
        if _env("LLM_ROUNDS"):
            cfg.max_llm_rounds = int(_env("LLM_ROUNDS"))
        if _env("MAX_DEBATE_ROUNDS"):
            cfg.max_debate_rounds = int(_env("MAX_DEBATE_ROUNDS"))
        if _env("STRUCTURED_RETRIES"):
            cfg.structured_retries = int(_env("STRUCTURED_RETRIES"))
        if _env("L1_MEMORY_MODE"):
            cfg.l1_memory_mode = _env("L1_MEMORY_MODE").strip().lower()
        if _env("MEMORY_DIR"):
            cfg.memory_dir = _env("MEMORY_DIR")
        if _env("MEMORY_ENABLED"):
            cfg.memory_enabled = _env("MEMORY_ENABLED").lower() in (
                "1", "true", "yes", "on")
        if _env("MEMORY_EXTRACT"):
            cfg.memory_extract = _env("MEMORY_EXTRACT").lower() in (
                "1", "true", "yes", "on")
        if _env("KB_DIR"):
            cfg.kb_dir = _env("KB_DIR")
        if _env("PROJECT_ROOT"):
            cfg.project_root = _env("PROJECT_ROOT")
        if _env("KB_INDEX_DIR"):
            cfg.kb_index_dir = _env("KB_INDEX_DIR")
        if _env("KB_EMBEDDER"):
            cfg.kb_embedder = _env("KB_EMBEDDER")
        if _env('KB_MODE'):
            cfg.kb_mode = _env('KB_MODE')
        if _env('KB_CONTEXT_TOKENS'):
            cfg.kb_context_tokens = int(_env('KB_CONTEXT_TOKENS'))
        if _env('KB_RERANKER_PATH'):
            cfg.kb_reranker_path = _env('KB_RERANKER_PATH')
        if _env("FIT_GROUPING"):
            cfg.fit_grouping = _env("FIT_GROUPING")
        if _env("SHELL_TOLERANCE"):
            cfg.shell_tolerance = float(_env("SHELL_TOLERANCE"))
        if _env("MS_PATHS"):
            cfg.multiple_scattering_paths = tuple(p.strip() for p in _env("MS_PATHS").split(",") if p.strip())
        cfg.validate_budgets()
        return cfg

    def l1_endpoint_config(self) -> Optional["XafsConfig"]:
        """Derived config for the L1 endpoint, or None when not configured.

        Unset l1 fields inherit the global endpoint; a configured L1 endpoint
        produces a config that ``create_chat_model`` can build directly.
        """
        if not (self.l1_base_url or self.l1_model or self.l1_api_key_env):
            return None
        return replace(
            self,
            base_url=self.l1_base_url or self.base_url,
            model=self.l1_model or self.model,
            api_key_env=self.l1_api_key_env or self.api_key_env,
        )

    def api_key(self) -> Optional[str]:
        """Return the API key from the environment, or None."""
        return os.environ.get(self.api_key_env) or None
