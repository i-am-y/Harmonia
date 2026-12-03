"""Track the evidence need independently of the wording and lifetime of a claim."""
from __future__ import annotations

import copy

from ..graph.repairs import ItemValidationError
from ..graph.targeted import issue_signature


QUESTION_INSTRUCTION = '''
先判断每项外部事实是否推进用户明确的研究问题。已提供的证据应复用，任务无关的内容可修正或移出结论。
一条与任务相关且尚缺文献原文的论点，记录一个 open MAJOR literature 问题，具体说明所需证据及适用范围。
如果用户明确要求回答该文献问题，初稿的“待核实”只证明当前结论有限，仍需记录尚未完成的文献核查任务。
只有该类问题且仍可补搜时，选择 unverified + search 并填写中立问题。标题、常识和样品输入不能证实外部论文结论。
同一论点兼有范围、推理或样品身份错误时，分别记录修订问题和确实需要追查的文献问题，先修订范围。
在 evidence_questions 中查看既有待验证问题。修订后复查仍有价值的问题，保留原所需证据及解除条件。
如果目标已改写或撤回，而一个新活跃论点或限定的待验证假说承接该问题，先为当前论点记录 open MAJOR literature 问题，
再在 question_updates 中用原 question_id、action=rebind、当前 issue_id 和理由关联它。未转移则沿用原问题记录。
只有明确偏离用户任务时，才填写 action=out_of_scope 和具体理由，issue_id 留空。无补搜结果不是反证。
支持或反证必须来自实际可见来源。仅撤回论点或换成通用拟合结论，不能验证文献事实。
'''


def supplement_capability(debate, policy, reviewed_round):
    rounds = max(0, policy.max_rounds - reviewed_round)
    batches = max(0, policy.max_batches - debate.get('supplement_batches', 0))
    return dict(enabled=policy.enabled, available=bool(policy.enabled and rounds and batches
                and not debate.get('supplement_stopped')),
                remaining_rounds=rounds, remaining_batches=batches,
                queries_per_batch=policy.max_queries,
                previously_attempted_issue_ids=[
                    i['issue_id'] for i in debate['issues']
                    if issue_signature(i) in debate.get('exhausted_gaps', [])
                ])


def check_search_priority(decisions, issues, capability, exhausted):
    if not capability['available']:
        return
    major = {}
    for issue in issues:
        if issue['status'] == 'open' and issue['severity'] in {'MAJOR', 'CRITICAL'}:
            major.setdefault(issue['claim_id'], []).append(issue)
    if 'REPORT' in major:
        return
    for decision in decisions:
        cid = decision['claim_id']
        blockers = major.get(cid, [])
        if (decision['assessment'] == 'unverified' and decision['action'] != 'search'
                and blockers and all(i['gap_type'] == 'literature' for i in blockers)
                and any(issue_signature(i) not in exhausted for i in blockers)):
            raise ItemValidationError(
                f'{cid} has only an open task-relevant literature gap and a remaining search budget. '
                'Return a search decision with a neutral question, what would distinguish support '
                'from counterevidence, and the applicable conditions.',
                'decisions', [cid])


def update_questions(debate, issues, decisions, updates, evidence):
    """Rebind only after a validated review on the currently visible evidence."""
    questions = copy.deepcopy(debate.get('evidence_questions', {}))
    by_issue = {i['issue_id']: i for i in issues}
    active = {c['claim_id']: c for c in debate['claims'] if not c.get('withdrawn')}
    decisions = {d['claim_id']: d for d in decisions}
    seen = set()
    for change in updates:
        qid = change.question_id
        question = questions.get(qid)
        if not question or question['status'] != 'pending' or qid in seen:
            raise ValueError(f'Duplicate or inactive evidence question: {qid}')
        seen.add(qid)
        if change.action == 'out_of_scope':
            if change.issue_id is not None:
                raise ValueError(f'Out-of-scope question must omit issue_id: {qid}')
            bound = by_issue.get(question['issue_id'])
            if bound and bound['status'] == 'open' and bound['claim_id'] in active:
                raise ValueError(f'Close the existing issue before dismissing its research question: {qid}')
            question.update(status='out_of_scope', disposition_reason=change.reason)
            continue
        target = by_issue.get(change.issue_id)
        if (not target or target['gap_type'] != 'literature'
                or target['severity'] not in {'MAJOR', 'CRITICAL'}
                or target['claim_id'] not in active
                or target['claim_revision'] != debate['claim_versions'][target['claim_id']]):
            raise ValueError(f'Evidence question {qid} needs an open literature issue on a current active claim')
        if target['status'] != 'open':
            # A reviewer may confirm the existing binding on the same turn
            # it resolves the issue. The normal citation gate below still
            # decides whether the research question was answered.
            if target['issue_id'] != question['issue_id']:
                raise ValueError(f'Evidence question {qid} cannot bind to another closed issue')
            continue
        if any(change.issue_id == q['issue_id'] for key, q in questions.items() if key != qid):
            raise ValueError(f'Evidence issue already belongs to a question: {change.issue_id}')
        question.update(issue_id=target['issue_id'], claim_id=target['claim_id'],
                        claim_revision=target['claim_revision'], disposition_reason=change.reason)

    linked = {q['issue_id'] for q in questions.values()}
    for issue in issues:
        if (issue['issue_id'] in linked or issue['gap_type'] != 'literature' or issue['status'] != 'open'
                or issue['severity'] not in {'MAJOR', 'CRITICAL'} or issue['claim_id'] not in active):
            continue
        qid = issue['issue_id']
        questions[qid] = dict(question_id=qid, original_issue_id=qid, issue_id=qid,
            claim_id=issue['claim_id'], claim_revision=issue['claim_revision'],
            needed_evidence=issue['needed_evidence'], resolution_criterion=issue['resolution_criterion'],
            status='pending', evidence_ids=[], attempts=[])

    for q in questions.values():
        if q['status'] != 'pending':
            continue
        issue = by_issue.get(q['issue_id'])
        claim = active.get(q['claim_id'])
        decision = decisions.get(q['claim_id'])
        q['active_binding'] = bool(claim and issue and issue['status'] == 'open')
        if decision and decision.get('search'):
            q['search_question'] = copy.deepcopy(decision['search'])
        if q['active_binding']:
            q['claim_revision'] = issue['claim_revision']
            q['evidence_revision'] = debate['evidence_revision']
            continue
        if not (claim and decision and decision['action'] == 'accept' and issue
                and issue['status'] == 'resolved'):
            continue
        citations = set(claim['evidence_ids'])
        scoped = {
            b['evidence_id'] for b in decision['basis']
            if b['relation'] in {'supports', 'contradicts'} and b['evidence_id'] in citations
        }
        scoped |= citations & {eid for a in q['attempts'] for eid in a.get('added_evidence_ids', [])}
        bound = sorted(eid for eid in scoped if evidence.get(eid, {}).get('kind') == 'literature')
        if bound:
            q.update(status='answered', evidence_ids=bound,
                     evidence_polarities={eid:evidence[eid].get('polarity') for eid in bound},
                     claim_revision=debate['claim_versions'][q['claim_id']],
                     evidence_revision=debate['evidence_revision'])
    return questions


def record_question_search(debate, issues, trace):
    issue_ids = {i['issue_id'] for i in issues}
    for question in debate.get('evidence_questions', {}).values():
        if question['status'] == 'pending' and question['issue_id'] in issue_ids:
            question['attempts'].append(dict(
                batch=trace['batch'], status=trace['status'],
                added_evidence_ids=trace.get('evidence_by_issue', {}).get(
                    question['issue_id'], trace['added_evidence_ids']),
            ))


def retain_pending_questions(debate, policy):
    """Expose still-unresolved needs in the terminal receipt."""
    questions = copy.deepcopy(list(debate.get('evidence_questions', {}).values()))
    for q in questions:
        if q['status'] != 'pending':
            continue
        if not policy.enabled:
            reason = 'supplement_disabled'
        elif debate.get('supplement_execution_incomplete'):
            reason = 'supplement_execution_failed'
        elif q['attempts'] and q['attempts'][-1]['status'] == 'no_new_information':
            reason = 'no_new_information'
        elif debate.get('supplement_batches', 0) >= policy.max_batches or debate['count'] >= 2*policy.max_rounds:
            reason = 'budget_exhausted'
        else:
            reason = 'insufficient_verified_support'
        q['unresolved_reason'] = reason
    return questions
