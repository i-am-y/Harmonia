"""Native graph adapter for the shared supplemental retrieval implementation."""
from __future__ import annotations

import copy
import json
from pathlib import Path
import uuid

from langchain_core.messages import HumanMessage, SystemMessage

from .evidence import evidence_for, build_evidence
from .l3_structured import _debate
from .runtime import invoke_checked
from .targeted import (EvidencePolicy, fingerprint, retrievable_issues, issue_signature,
                       invalidate_review, select_context)


def create_supplement_node(llm, config, knowledge=None):
    policy = EvidencePolicy.from_config(config)
    def node(state):
        from ..kb.targeted import retrieve_supplement
        from ..workbench.common import write
        from ..workbench.sources import resolve_card
        from ..kb.audited_deepseek import STAGE
        d = copy.deepcopy(_debate(state))
        issues = retrievable_issues(d)
        if (not issues or not policy.enabled or d.get('count', 0) >= 2*policy.max_rounds
                or d.get('supplement_batches', 0) >= policy.max_batches):
            return {'debate_state': d, 'stage_status': {'L3-supplement': {'state':'skipped'}}}
        batch = d.get('supplement_batches', 0)+1
        d['supplement_batches'] = batch
        folder = Path(config.runtime_dir).expanduser()/'l3_evidence'/uuid.uuid4().hex
        def record(name, value):
            write(folder/name, value)
        def invoke(part, stage, system, packet, schema, check):
            if config.model != 'deepseek-v4-flash':
                raise ValueError('Supplemental model calls require configured deepseek-v4-flash')
            token = STAGE.set(stage)
            try:
                value, status = invoke_checked(llm, [SystemMessage(content=system+'\nJSON schema:\n'+
                    json.dumps(schema.model_json_schema(), ensure_ascii=False)),
                    HumanMessage(content=json.dumps(packet, ensure_ascii=False))],
                    config.structured_retries, schema, check)
            finally:
                STAGE.reset(token)
            record(part+'/structured_status.json', status)
            if value is None:
                raise RuntimeError('Targeted evidence model response failed validation')
            return value.model_dump(), status
        old_cards = list(state.get('supplemental_cards') or [])
        native = state.get('kb_evidence_archive') or state.get('kb_evidence') or ''
        try:
            known_chunks = {c['chunk_id'] for c in old_cards}
            if knowledge is not None:
                known_chunks.update(c['id'] for c in getattr(knowledge, '_chunks', [])
                                    if c.get('content') and c['content'] in native)
            cards, trace = retrieve_supplement(base=knowledge, policy=policy, issues=issues,
                claims=d['claims'], question='\n'.join(state.get('user_questions') or []),
                experiment_context=state.get('experiment_context') or {}, fit=state.get('exafs_fit_data') or {},
                known_chunk_ids=known_chunks,
                expected_revision=d.get('knowledge_revision') or (state.get('rag_trace') or {}).get('knowledge_revision'),
                seen_queries=d.get('seen_queries', []), invoke=invoke, record=record, resolve=resolve_card,
                domain=config.domain,review_state=d)
            added = []
            for card in cards:
                # A leading newline would mutate the previous block's hashed
                # content and silently rename every old source at the boundary.
                block = f"[Source: {card['source']}]\n{card['text']}\n"
                eid = next(iter(build_evidence(None, None, literature=block)['items']))
                card['native_evidence_id'] = eid
                added.append(eid)
                native += block
            full = build_evidence(state.get('exafs_fit_data'), state.get('fit_verdict'),
                                  state.get('material_context', ''), native)
            archive = {eid:dict(id=eid, kind='literature', text=item['content'], chunk_id=eid)
                       for eid,item in full['items'].items() if item['kind']=='literature'}
            d['visible_literature_ids'] = select_context(archive, d['claims'], d['issues'], added,
                policy, lambda text:len(text.encode('utf-8')))
            d['knowledge_revision'] = trace.get('knowledge_revision', d.get('knowledge_revision'))
            d.setdefault('seen_queries', []).extend(trace.get('query_hashes', []))
            if trace['status'] in {'unavailable', 'failed'}:
                d['supplement_execution_incomplete'] = True
                d['supplement_stopped'] = True
            d.setdefault('exhausted_gaps', []).extend(issue_signature(i) for i in issues)
            d.setdefault('supplement_trace', []).append(dict(batch=batch, status=trace['status'],
                reason=trace.get('reason'), added_evidence_ids=added, issue_ids=[i['issue_id'] for i in issues],
                artifact_directory=str(folder), seconds=trace.get('seconds')))
            invalidate_review(d)
            record('context.json', dict(visible_evidence_ids=d['visible_literature_ids'],
                                       new_evidence_ids=added, knowledge_revision=d.get('knowledge_revision')))
            return {'debate_state':d, 'kb_evidence_archive':native,
                    'supplemental_cards':old_cards+cards,
                    'stage_status':{'L3-supplement':{'state':'ok' if trace['status']!='unavailable' else 'failed',
                                                   'result':trace['status'],'batch':batch}}}
        except Exception as exc:
            record('failure.json', dict(error_type=type(exc).__name__,message=str(exc)))
            d['supplement_execution_incomplete'] = True
            d['supplement_stopped'] = True
            d.setdefault('exhausted_gaps', []).extend(issue_signature(i) for i in issues)
            d.setdefault('supplement_trace', []).append(dict(batch=batch,status='failed',
                error_type=type(exc).__name__,issue_ids=[i['issue_id'] for i in issues],artifact_directory=str(folder)))
            invalidate_review(d)
            return {'debate_state':d,'stage_status':{'L3-supplement':{'state':'failed','error_type':type(exc).__name__}}}
    return node
