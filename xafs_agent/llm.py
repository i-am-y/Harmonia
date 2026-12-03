"""Chat-model factory for the XAFS agent.

All endpoints are OpenAI-compatible (ChatOpenAI + base_url), which covers
DeepSeek, local vLLM/Ollama deployments, and the post-trained model once it is
served. Function calling is required by the ReAct loop — the SFT data is
tool_calls-formatted, so the serving stack must expose it.
"""

from __future__ import annotations

from typing import Optional
from urllib.parse import urlsplit

from langchain_openai import ChatOpenAI

from .config import XafsConfig


class LLMConfigError(RuntimeError):
    """The endpoint is not usable (missing key, missing function calling...)."""


def create_chat_model(config: XafsConfig, *, isolated_clients: bool = False) -> ChatOpenAI:
    """Build the chat model for ``config``.

    Raises:
        LLMConfigError: when the API key is missing — the caller can then
            degrade gracefully (dry-run) instead of crashing mid-pipeline.
    """
    key = config.api_key()
    if not key:
        raise LLMConfigError(
            f"API key missing: set the environment variable "
            f"'{config.api_key_env}' (or point XAFS_AGENT_API_KEY_ENV at the "
            "right variable). The ReAct loop cannot run without an endpoint."
        )
    config.validate_budgets()
    options = {}
    extra_body = {}
    if config.max_output_tokens is not None:
        if urlsplit(config.base_url).hostname == 'api.deepseek.com':
            # Current ChatOpenAI renames max_tokens to max_completion_tokens.
            # DeepSeek documents max_tokens; extra_body preserves the wire key.
            extra_body['max_tokens'] = config.max_output_tokens
        else:
            options['max_tokens'] = config.max_output_tokens
    if config.thinking_mode:
        extra_body['thinking'] = {'type': config.thinking_mode}
    if extra_body:
        options['extra_body'] = extra_body
    if isolated_clients:
        # Reviewer owns an event loop and closes its clients at the stage boundary.
        # LangChain's default HTTP pools are cached across model instances.
        from openai import DefaultAsyncHttpxClient, DefaultHttpxClient
        options['http_client'] = DefaultHttpxClient(timeout=config.timeout_seconds)
        options['http_async_client'] = DefaultAsyncHttpxClient(timeout=config.timeout_seconds)
    return ChatOpenAI(
        model=config.model,
        base_url=config.base_url,
        api_key=key,
        temperature=config.temperature,
        timeout=config.timeout_seconds,
        max_retries=0,  # ManagedModel owns retries and shared request admission.
        **options,
    )
