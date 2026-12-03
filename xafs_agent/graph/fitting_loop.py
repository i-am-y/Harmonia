"""Bounded tool execution with host-bound inputs and retained failure evidence."""
import json
from langchain_core.messages import SystemMessage, ToolMessage, HumanMessage
from .l1_recovery import directive,report_errors,repair_feedback,request_key,tool_block_reason,observations_from_messages

class BoundedFittingAgent:
    def __init__(self, model, system_prompt, tools):
        self.model = model.bind_tools(tools)
        self.prompt = system_prompt
        self.tools = {t.name: t for t in tools}

    def invoke(self, state, config=None):
        cfg = config or {}
        from .budgets import repair_budget, positive_budget
        limits = {k: positive_budget(cfg.get(k, v), k) for k, v in
                  [('max_llm_rounds', 12), ('max_fit_calls', 3), ('max_tool_calls', 30)]}
        if any(v < 1 for v in limits.values()):
            raise ValueError('L1 budgets must be positive integers')
        messages = list(state['messages'])
        from ..science.l1_contract import REPORT_VERSION
        scientific='validate_exafs_fit' in self.tools and (REPORT_VERSION in self.prompt or 'xafs-l1-report-v1' in self.prompt)
        observed=[];validations={};seen=set();repairs=0;repair_limit=repair_budget(cfg.get('structured_retries',2))
        spec = None
        if state.get('task_contract') is not None:
            from ..science.task_contract import TaskSpec, render_task
            spec = TaskSpec.model_validate(state['task_contract'])
            if list(state.get('requested_quantities', spec.requested_quantities)) != spec.requested_quantities or state.get('l1_task_kind', spec.kind) != spec.kind:
                raise ValueError('State intent conflicts with the visible task contract')
            if spec.min_fit_candidates > limits['max_fit_calls']:
                raise ValueError('Task candidate requirement exceeds fit-call budget')
            if not any(spec.identity() in str(getattr(m, 'content', '')) for m in messages):
                messages.append(HumanMessage(content=render_task(spec)))
        if scientific:observed,validations=observations_from_messages(messages)
        tools_used = fits = 0
        tools_executed = fits_executed = 0
        log = []
        status = {'state': 'ok'}
        base_count = len(messages)
        from ..kb.audited_deepseek import L1_ROUND
        from ..memory.l1_progressive import L1RunMemory, MEMORY_TOOL
        memory = L1RunMemory(state, cfg['engine_config']) if scientific and MEMORY_TOOL in self.tools else None
        for turn in range(limits['max_llm_rounds']):
            if scientific:
                messages.append(HumanMessage(content=directive(observed,validations,turns_left=limits['max_llm_rounds']-turn,
                    fit_calls_left=max(0,limits['max_fit_calls']-fits),tool_calls_left=max(0,limits['max_tool_calls']-tools_used),
                    comparison=state.get('l1_task_kind')=='comparison',requested_quantities=state.get('requested_quantities',('bond_length',)))))
            try:
                if memory:
                    execution = json.loads(messages[-1].content.split('\n', 1)[1])
                    prompt = memory.context(self.prompt, messages, base_count, execution, turn + 1)
                else:
                    prompt = [SystemMessage(content=self.prompt)] + messages
                model_round = L1_ROUND.set(turn + 1)
                try:
                    response = self.model.invoke(prompt)
                finally:
                    L1_ROUND.reset(model_round)
            except Exception as exc:
                status = dict(state='failed', reason='model_execution_error', error_type=type(exc).__name__)
                break
            messages.append(response)
            calls = getattr(response, 'tool_calls', []) or []
            if not calls:
                if not isinstance(response.content, str) or not response.content.strip():
                    status = dict(state='failed', reason='empty_or_nontext_final')
                elif scientific:
                    errors=report_errors(response.content,observed,validations,requested_quantities=state.get('requested_quantities',('bond_length',)))
                    if state.get('l1_task_kind') == 'comparison':
                        from ..science.l1_contract import review_final
                        final, _, _ = review_final(response.content, observed, validations,
                            requested_quantities=state.get('requested_quantities', ('bond_length',)))
                        if final is not None and final.get('comparison') is None:
                            errors.append('missing_requested_comparison')
                        if len(observed) < (spec.min_fit_candidates if spec else 2):
                            errors.append('insufficient_comparison_candidates')
                    if errors and repairs<repair_limit and turn+1<limits['max_llm_rounds']:
                        repairs+=1;messages.append(HumanMessage(content=repair_feedback(errors)))
                        log.append(dict(event='report_repair_requested',errors=errors,repair=repairs));continue
                    status=dict(state='failed',reason='report_contract',errors=errors) if errors else dict(state='ok',method='model_report_with_explicit_host_feedback',structured_repairs=repairs)
                break
            for call in calls:
                name, ident = call.get('name'), call.get('id', '')
                arguments = dict(call.get('args') or {})
                tool = self.tools.get(name)
                executed = False
                block=tool_block_reason(name,arguments,fits_used=fits,tools_used=tools_used,max_fits=limits['max_fit_calls'],max_tools=limits['max_tool_calls'],seen_fit_requests=seen,validated_fit_ids=set(validations)) if scientific else None
                if scientific and repairs and name=='fit_exafs':block='report_repair_does_not_allow_new_fit'
                if block or tools_used >= limits['max_tool_calls'] or (name == 'fit_exafs' and fits >= limits['max_fit_calls']):
                    result = {'error': 'Tool call blocked; validate existing results and return the bound final report.', 'error_code': block or 'budget_exhausted'}
                    status = dict(state='partial', reason='tool_budget_exhausted')
                elif tool is None:
                    result = {'error': 'Unknown tool', 'error_code': 'unknown_tool'}
                else:
                    tools_used += 1
                    fits += name == 'fit_exafs'
                    try:
                        schema = tool.get_input_schema().model_fields
                        if set(arguments) - set(schema):
                            raise ValueError('Unsupported tool arguments')
                        fixed = state.get('fixed_tool_args', {}).get(name, {})
                        if name == 'fit_exafs' and spec is not None:
                            for key, value in spec.fixed_fit_args.items():
                                if key in fixed and fixed[key] != value:
                                    raise ValueError('Tool bindings conflict with the visible task contract')
                            fixed = {**fixed, **spec.fixed_fit_args}
                            if fits_executed == 0:
                                fixed = {**fixed, **spec.first_fit_args}
                        fixed = {k: v for k, v in fixed.items() if k in schema}
                        conflict = [k for k, v in fixed.items() if k in arguments and arguments[k] != v]
                        if conflict:
                            raise ValueError('Host-fixed arguments cannot be changed: ' + ', '.join(conflict))
                        original = dict(arguments)
                        arguments.update(fixed)
                        if scientific and name=='validate_exafs_fit' and arguments.get('fit_id') not in {f['fit_id'] for f in observed}:
                            raise ValueError('Validation must reference an actually returned fit_id')
                        if scientific and name=='fit_exafs':
                            effective_key=request_key(name,arguments)
                            if effective_key in seen:raise ValueError('Duplicate effective fit request')
                            seen.add(effective_key)
                        # Transcript records the actual dispatched arguments, with the original preserved separately.
                        call['args'] = arguments
                        log.append(dict(tool_call_id=ident, tool=name, proposed=original, effective=arguments))
                        executed = True
                        tools_executed += 1
                        fits_executed += name == 'fit_exafs'
                        if name == MEMORY_TOOL and memory is not None:
                            result = memory.read(arguments, messages)
                        elif cfg.get('controller') is not None:
                            from ..operations.concurrency import execute_tool
                            result = execute_tool(tool, arguments, ident, cfg['engine_config'], cfg['controller'])
                        else:
                            result = tool.invoke(arguments)
                        if scientific:
                            value=json.loads(result) if isinstance(result,str) else result
                            if name=='fit_exafs' and value.get('fit_id'):observed.append(value)
                            if name=='validate_exafs_fit':
                                if value.get('fit_id')!=arguments['fit_id']:raise ValueError('Unbound validation response')
                                validations[arguments['fit_id']]=value
                    except Exception as exc:
                        result = {'error': f'{type(exc).__name__}: {exc}', 'error_code': 'tool_execution_error'}
                content = result if isinstance(result, str) else json.dumps(result, ensure_ascii=False, allow_nan=False)
                messages.append(ToolMessage(content=content, name=name, tool_call_id=ident))
                if not executed:
                    log.append(dict(tool_call_id=ident, tool=name, executed=False))
        else:
            status = dict(state='partial', reason='max_llm_rounds')
        status.update(structured_repairs=repairs, structured_repair_budget=repair_limit,
                      actual_fit_calls=fits_executed, actual_tool_calls=tools_executed,
                      charged_fit_requests=fits, charged_tool_requests=tools_used)
        receipt = None
        if memory is not None:
            receipt = memory.finish(messages, dict(turns_left=limits['max_llm_rounds'] - turn - 1,
                fit_calls_left=limits['max_fit_calls'] - fits, tool_calls_left=limits['max_tool_calls'] - tools_used), status)
        return dict(messages=messages, l1_status=status, tool_execution_log=log, l1_memory=receipt)
