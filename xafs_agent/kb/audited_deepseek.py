"""Visible-only streaming DeepSeek adapter for reproducible RAG experiments.

Each actual HTTP request has immutable request/response/timing receipts. A real
wall deadline covers the complete stream; reasoning fields and headers are never
retained. ResourceController can wrap this adapter just like the normal model.
"""
from __future__ import annotations

import asyncio
from contextvars import ContextVar
from datetime import datetime, timezone
import json
from pathlib import Path
import threading
import time

import httpx
from langchain_core.messages import AIMessage

STAGE = ContextVar('top15_metric_stage', default='outside_graph')
L1_ROUND = ContextVar('l1_model_round', default=None)


def atomic_json(path, value):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(path.suffix + '.tmp')
    temp.write_text(json.dumps(value, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
    temp.replace(path)


class ProviderHTTPError(RuntimeError):
    def __init__(self, status_code):
        self.status_code = status_code
        super().__init__('DeepSeek HTTP ' + str(status_code))


def messages_for_wire(prompt):
    messages = prompt.to_messages() if hasattr(prompt, 'to_messages') else prompt
    if isinstance(messages, str):
        return [dict(role='user', content=messages)]
    rows = []
    for message in messages:
        if isinstance(message, dict):
            row = {k: message[k] for k in ('role', 'content', 'tool_call_id', 'tool_calls') if k in message}
        else:
            role = {'human': 'user', 'system': 'system', 'ai': 'assistant', 'tool': 'tool'}[message.type]
            row = dict(role=role, content=message.content)
            if role == 'tool':
                row['tool_call_id'] = message.tool_call_id
            if getattr(message, 'tool_calls', None):
                row['tool_calls'] = [dict(id=t['id'], type='function', function=dict(name=t['name'],
                    arguments=json.dumps(t['args'], ensure_ascii=False))) for t in message.tool_calls]
        rows.append(row)
    return rows


class AuditedDeepSeek:
    def __init__(self, config, directory, *, tools=None, shared=None):
        if config.model != 'deepseek-v4-flash':
            raise ValueError('This experiment only authorizes deepseek-v4-flash')
        if not config.api_key():
            raise ValueError('Configured DeepSeek credential is unavailable')
        self.config = config
        self.directory = Path(directory)
        self.directory.mkdir(parents=True, exist_ok=True)
        self.tools = tools
        existing=[int(p.name.split('.')[0].split('_')[1]) for p in self.directory.glob('call_*.request.json')]
        self.shared = shared or dict(lock=threading.Lock(), sequence=max(existing,default=0))

    def bind_tools(self, tools, **kwargs):
        from langchain_core.utils.function_calling import convert_to_openai_tool
        if kwargs:
            raise ValueError('Unsupported binding options in the bounded evaluation adapter')
        return AuditedDeepSeek(self.config, self.directory,
                              tools=[convert_to_openai_tool(t) for t in tools], shared=self.shared)

    def invoke(self, prompt, **kwargs):
        if kwargs:
            raise ValueError('Unexpected per-request override; freeze model settings explicitly')
        with self.shared['lock']:
            self.shared['sequence'] += 1
            index = self.shared['sequence']
        prefix = self.directory / f'call_{index:05d}'
        if prefix.with_suffix('.request.json').exists():
            raise FileExistsError('Refusing to overwrite an actual model request receipt')
        payload = dict(model=self.config.model, messages=messages_for_wire(prompt),
            temperature=self.config.temperature, max_tokens=self.config.max_output_tokens or 16000,
            thinking={'type': self.config.thinking_mode or 'disabled'}, stream=True,
            stream_options={'include_usage': True})
        if self.tools:
            payload['tools'] = self.tools
        atomic_json(prefix.with_suffix('.request.json'), payload)
        record = dict(call_id=index, stage=STAGE.get(), l1_round=L1_ROUND.get(), requested_model=self.config.model,
            started_utc=datetime.now(timezone.utc).isoformat(), status='running',
            http_dispatched=False, dispatch_offset_seconds=None,
            api_ttft_seconds=None, first_model_token_seconds=None, first_model_token_kind=None,
            returned_models=[], usage=None, finish_reason=None,
            deadline_seconds=self.config.timeout_seconds,
            ttft_definition='HTTP dispatch to first nonempty delta.content; excludes roles, heartbeats and reasoning',
            first_model_token_definition='HTTP dispatch to the first nonempty generated SSE content, tool function field or reasoning field; excludes envelopes, roles and empty deltas')
        atomic_json(prefix.with_suffix('.timing.json'), record)
        start = time.perf_counter()
        text, tool_fragments = [], {}

        async def perform():
                async with httpx.AsyncClient(timeout=self.config.timeout_seconds) as client:
                    record['http_dispatched']=True
                    record['dispatch_offset_seconds']=time.perf_counter()-start
                    async with client.stream('POST', self.config.base_url.rstrip('/')+'/chat/completions',
                        headers={'Authorization': 'Bearer '+self.config.api_key()}, json=payload) as response:
                        if response.status_code != 200:
                            raise ProviderHTTPError(response.status_code)
                        async for line in response.aiter_lines():
                            if not line.startswith('data:'):
                                continue
                            data = line[5:].strip()
                            if not data or data == '[DONE]':
                                continue
                            body = json.loads(data)
                            model = body.get('model')
                            if model and model not in record['returned_models']:
                                record['returned_models'].append(model)
                            if isinstance(body.get('usage'), dict):
                                record['usage'] = {k: body['usage'][k] for k in (
                                    'prompt_tokens', 'completion_tokens', 'total_tokens',
                                    'prompt_cache_hit_tokens', 'prompt_cache_miss_tokens') if k in body['usage']}
                            for choice in body.get('choices') or []:
                                if choice.get('finish_reason'):
                                    record['finish_reason'] = choice['finish_reason']
                                delta = choice.get('delta') or {}
                                visible = delta.get('content')
                                fragments = delta.get('tool_calls') or []
                                if record['first_model_token_seconds'] is None:
                                    kind = ('reasoning' if delta.get('reasoning_content') else
                                            'content' if visible else
                                            'tool' if any((f.get('function') or {}).get('name') or
                                                          (f.get('function') or {}).get('arguments')
                                                          for f in fragments) else None)
                                    if kind:
                                        record['first_model_token_seconds'] = time.perf_counter()-start-record['dispatch_offset_seconds']
                                        record['first_model_token_kind'] = kind
                                if isinstance(visible, str) and visible:
                                    if record['api_ttft_seconds'] is None:
                                        record['api_ttft_seconds'] = time.perf_counter()-start-record['dispatch_offset_seconds']
                                    text.append(visible)
                                for fragment in fragments:
                                    target = tool_fragments.setdefault(fragment['index'], dict(id='', name='', arguments=''))
                                    if fragment.get('id'):
                                        target['id'] = fragment['id']
                                    function = fragment.get('function') or {}
                                    target['name'] += function.get('name') or ''
                                    target['arguments'] += function.get('arguments') or ''
        async def bounded():
            return await asyncio.wait_for(perform(),timeout=self.config.timeout_seconds)

        try:
            asyncio.run(bounded())
            content = ''.join(text)
            if not content and not tool_fragments:
                raise ValueError('DeepSeek returned no visible content')
            usage = record['usage']
            normalized = dict(input_tokens=usage['prompt_tokens'], output_tokens=usage['completion_tokens'],
                              total_tokens=usage['total_tokens']) if usage else None
            tool_calls = [dict(id=t['id'], name=t['name'], args=json.loads(t['arguments']))
                          for _, t in sorted(tool_fragments.items())]
            result = AIMessage(content=content, tool_calls=tool_calls,
                response_metadata={'finish_reason': record['finish_reason']}, usage_metadata=normalized)
            record['status'] = 'completed'
            return result
        except BaseException as exc:
            record['status'] = 'failed'
            record['error_type'] = type(exc).__name__
            if isinstance(exc, (httpx.TimeoutException, asyncio.TimeoutError)):
                raise TimeoutError('DeepSeek request exceeded its transport timeout') from exc
            raise
        finally:
            record['seconds'] = time.perf_counter()-start
            record['visible_characters'] = sum(len(x) for x in text)
            record['billing_known'] = record['usage'] is not None
            atomic_json(prefix.with_suffix('.response.json'), dict(content=''.join(text),
                tool_calls=list(tool_fragments.values()), finish_reason=record['finish_reason'],
                usage=record['usage'], returned_models=record['returned_models']))
            atomic_json(prefix.with_suffix('.timing.json'), record)
