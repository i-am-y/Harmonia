"""Bounded model calls with response receipts and per-run replay.

Only visible content, parsed tool calls, usage and a recognized public finish
reason are retained; provider reasoning fields and HTTP headers are never journalled.
"""
import time
from langchain_core.messages import AIMessage, message_to_dict, messages_from_dict
from .common import fingerprint
from .runtime import CURRENT_RUN


def visible_message(message):
    if isinstance(message, AIMessage):
        content = message.content
        if isinstance(content,list):
            content = [b for b in content if isinstance(b,str) or
                       isinstance(b,dict) and b.get('type') in {'text','output_text'}]
        finish=(message.response_metadata or {}).get('finish_reason')
        metadata={'finish_reason':finish} if isinstance(finish,str) and finish in {'stop','length','tool_calls','function_call','content_filter','eos','max_tokens','max_output_tokens'} else {}
        return AIMessage(content=content,tool_calls=message.tool_calls,response_metadata=metadata,
                         usage_metadata=message.usage_metadata,
                         invalid_tool_calls=message.invalid_tool_calls)
    return message


class ManagedModel:
    def __init__(self, model, controller, identity='', binding=None):
        self.model, self.controller = model, controller
        self.identity, self.binding = identity, binding or []

    def bind_tools(self, tools, **kwargs):
        binding = [dict(name=t.name, schema=t.get_input_schema().model_json_schema()) for t in tools]
        return ManagedModel(self.model.bind_tools(tools,**kwargs),self.controller,self.identity,binding)

    def invoke(self, prompt, **kwargs):
        session = CURRENT_RUN.get()
        messages = prompt.to_messages() if hasattr(prompt,'to_messages') else prompt
        request = [message_to_dict(visible_message(m)) for m in messages] if isinstance(messages,list) else messages
        if isinstance(request,list):
            for m in request: m['data'].pop('id',None)
        key = 'llm:' + fingerprint(dict(model=self.identity,binding=self.binding,prompt=request,kwargs=kwargs))
        from .stage_cache import CURRENT_STAGE_SCOPE
        scope = CURRENT_STAGE_SCOPE.get()
        if scope is not None:
            key = 'llm:' + fingerprint(dict(model=self.identity, binding=self.binding, prompt=request,
                                           kwargs=kwargs, stage_operation=scope))
        if session:
            with session.operation_lock(key):
                return self._execute(prompt,kwargs,session,key,request)
        return self._execute(prompt,kwargs,session,key,request)

    def _execute(self,prompt,kwargs,session,key,request):
        cached = session.get(key) if session else None
        if cached is not None:
            session.event('operation_reused',kind_of_operation='llm')
            return messages_from_dict([cached['response']])[0]
        start = time.perf_counter()
        # SDK retries are disabled for managed production clients; every retry is
        # admitted through the same global limiter and gets its own usage event.
        attempts = self.controller.config.max_retries+1
        for attempt in range(attempts):
            try:
                with self.controller.llm_slot():
                    response = visible_message(self.model.invoke(prompt,**kwargs))
                break
            except Exception as exc:
                code = getattr(exc,'status_code',None)
                transient = isinstance(exc,(TimeoutError,ConnectionError)) or type(exc).__name__ in {
                    'APITimeoutError','APIConnectionError','RateLimitError'} or code in {408,429,500,502,503,504}
                if session: session.event('llm_failed',attempt=attempt+1,error_type=type(exc).__name__,
                                          transient=transient,billing_status='unknown')
                if not transient or attempt+1 == attempts: raise
                time.sleep(min(8,2**attempt))
        if session:
            session.put(key,'llm',dict(request=request,response=message_to_dict(response)))
            session.event('llm_finished',seconds=time.perf_counter()-start,
                          usage=getattr(response,'usage_metadata',None))
        return response
