"""Version-bound review decisions; validates provenance, never scientific truth."""
from __future__ import annotations

import copy
import json
import re
from collections import Counter
from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, model_validator
from .repairs import ItemValidationError

PROTOCOL = 'xafs-review-decisions-v3'
ALLOWED_ACTIONS = {'supported': ('accept',), 'withdrawn': ('accept',),
    'unverified': ('search', 'revise', 'retain_gap'), 'contradicted': ('revise', 'withdraw'),
    'reasoning_error': ('revise', 'withdraw'), 'scope_mismatch': ('revise', 'withdraw')}


class DecisionBasis(BaseModel):
    model_config = ConfigDict(extra='forbid')
    evidence_id: str
    quote: str | None = Field(default=None,min_length=8,max_length=500)
    excerpt_id: str | None = Field(default=None,pattern=r'^basis_[a-f0-9]{24}$')
    relation: Literal['supports','contradicts','limits','context']

    @model_validator(mode='after')
    def one_basis_selector(self):
        if (self.quote is None)==(self.excerpt_id is None):
            raise ValueError('Use exactly one immutable excerpt_id or literal quote')
        return self


class SearchQuestion(BaseModel):
    model_config = ConfigDict(extra='forbid')
    question: str = Field(min_length=12,max_length=600)
    missing_information: str = Field(min_length=12,max_length=500)
    discriminating_result: str = Field(min_length=12,max_length=500)
    conditions: str = Field(min_length=1,max_length=500)
    perspectives: list[Literal['support','counterevidence','limits']] = Field(min_length=3,max_length=3)


class ReviewDecision(BaseModel):
    model_config = ConfigDict(extra='forbid', json_schema_extra={
        'oneOf': [{'properties': {'assessment': {'const': assessment}, 'action': {'enum': list(actions)}},
                   'required': ['assessment', 'action']} for assessment, actions in ALLOWED_ACTIONS.items()]})
    claim_id: str
    claim_revision: int = Field(ge=1)
    evidence_revision: str = Field(pattern=r'^[a-f0-9]{64}$')
    assessment: Literal['supported','unverified','contradicted','reasoning_error','scope_mismatch','withdrawn']
    action: Literal['accept','revise','withdraw','search','retain_gap']
    issue_ids: list[str] = Field(max_length=40)
    reason: str = Field(min_length=12,max_length=700)
    basis: list[DecisionBasis] = Field(default_factory=list,max_length=3)
    claim_excerpt: str = Field(default='',max_length=500)
    inference_error: str = Field(default='',max_length=700)
    search: SearchQuestion | None = None

    @model_validator(mode='after')
    def legal_assessment_action(self):
        allowed = ALLOWED_ACTIONS[self.assessment]
        if self.action not in allowed:
            raise ValueError('Assessment and recommended action contradict each other: claim_id=' + repr(self.claim_id)
                + ', assessment=' + repr(self.assessment) + ', action=' + repr(self.action)
                + '; allowed_actions=' + repr(list(allowed))
                + '. Assess the WHOLE claim, not only whether its numbers were copied correctly. '
                  'If an inference exceeds its evidence, diagnose the actual scope/reasoning issue with the required '
                  'claim excerpt and basis. Never change a decision to accept merely to satisfy the schema.')
        return self


DECISION_INSTRUCTION = '''
本次审查必须返回decisions，逐条覆盖给定claims（含撤回记录；最终来源审查仅活跃论点）。
decisions的claim_id必须与required_decision_ids完全一致，不要把claim_versions里的所有名称当作输出清单。
如存在open REPORT问题，再加一条REPORT决策。复制claim_versions和evidence_revision，不自行生成版本。
若本次新建REPORT问题，可按conditional_decision_ids增加REPORT；无REPORT问题时禁止额外返回REPORT整体通过项。
每条decisions含claim_id、claim_revision、evidence_revision、assessment、action、issue_ids、reason。
issue_ids须覆盖该目标全部open问题（MINOR也包括），可包含已解决问题，禁止跨目标。
assessment/action：supported→accept；withdrawn→accept（确认撤回，原重大问题须已解决）；
unverified→search/revise/retain_gap；contradicted/reasoning_error/scope_mismatch→revise/withdraw。
assessment评价整个论点：数值引用正确并不自动证明机理或身份推断成立。若需要修改超范围推断，
应具体诊断scope_mismatch/reasoning_error（提供所需原文及依据），不要输出supported+revise。
保留已正确的独立决策；不得为了合法组合将真实待修订论点改为accept。
没有支持≠反驳；不能以怀疑或置信度强制撤回。已合理限定且有依据的假说可以supported/accept，不强制制造缺陷。
contradicted须basis中至少一条relation=contradicts的实际来源依据；scope_mismatch须实际basis依据。
每条basis复制basis_selectors给出的evidence_id和excerpt_id，并给relation；不要转写quote。
excerpt_id由程序绑定该条可见来源的完整原文/规范记录，它不是额外证据。必须实际核对其内容与论点。
旧的quote方式仅兼容逐字原文（至少8字符），不能与excerpt_id同时提供，不能改写数字/拼写。
contradicted/reasoning_error/scope_mismatch还须claim_excerpt，逐字摘自该论点（至少8字符）；
reasoning_error另给inference_error说明具体错误推理步骤（至少12字符）。这些是待审判断，不是程序已证明真伪。
只有unverified且真正可由文献回答时才search。相同目标还有existing_evidence/wording/sample_experiment/fit_qualification重大问题时，先revise，旧版本不补搜。
不同论点可分别决策；无需让其他独立文献缺口等待。REPORT身份/数值问题先修订，禁止补搜。
search必填search对象：question（待判别的中立问题）、missing_information（已有证据为何不足）、
discriminating_result（哪些结果可帮助区分解释）、conditions（样品和条件范围）、
perspectives固定为["support","counterevidence","limits"]。前三项至少12字符。不得只问如何证明原论点。
其他action的search必须为null或不填。accept不能同时保留该目标的open MAJOR/CRITICAL问题。
非accept必须有同目标、仍open的MAJOR/CRITICAL问题，并在issues与issue_ids中具体对应；仅有MINOR提醒不足以要求修改。
若存在真实重大缺陷，按问题契约具体写明依据、缺失证据和解除条件；不要为消除契约错误自动改成accept，也不要凭空制造重大问题。
处理动作可随证据/论点版本变化，原问题定义、严重程度、所需证据及解除标准仍由程序固定，不通过改写标准消除质疑。
'''


def evidence_text(value):
    return value if isinstance(value,str) else json.dumps(value,ensure_ascii=False,sort_keys=True)


def basis_selectors(evidence):
    from .targeted import fingerprint
    return [dict(evidence_id=eid,excerpt_id='basis_'+fingerprint([eid,evidence_text(value)])[:24])
            for eid,value in evidence.items()]


def decision_scope(debate,include_withdrawn=True):
    ids=[c['claim_id'] for c in debate['claims'] if include_withdrawn or not c.get('withdrawn')]
    if any(i['claim_id']=='REPORT' and i['status']=='open' for i in debate.get('issues',[])):ids.append('REPORT')
    return ids


def _compact(value):
    return re.sub(r'\s+','',value)


def check_id_coverage(actual, expected, label, *, allowed_extra=(), collection=None):
    """Preserve exact coverage and report the smallest repair scope."""
    counts = Counter(actual)
    expected = set(expected)
    extra = set(counts) - expected - set(allowed_extra)
    missing = expected - set(counts)
    duplicate = {cid for cid, count in counts.items() if count > 1}
    if not (missing or extra or duplicate):
        return
    message = f'{label}: missing={sorted(missing)}, extra={sorted(extra)}, duplicate={sorted(duplicate)}'
    if collection is not None:
        raise ItemValidationError(message, collection, sorted(missing | (duplicate & expected)),
                                  discard_ids=sorted(extra | (duplicate - expected)), repair_coverage=True)
    raise ValueError(message)


def validate_decisions(decisions, debate, evidence, audits=None, *, include_withdrawn=True):
    """Checks coverage, versions, literal bases and legal routes, not model accuracy."""
    rows={c['claim_id']:c for c in debate['claims'] if include_withdrawn or not c.get('withdrawn')}
    issues={i['issue_id']:i for i in debate.get('issues',[])}
    if any(i['claim_id']=='REPORT' and i['status']=='open' for i in issues.values()):
        rows['REPORT']={'claim_id':'REPORT','text':debate.get('report_title','')}
    parsed=[ReviewDecision.model_validate(d) for d in decisions]
    check_id_coverage([d.claim_id for d in parsed], rows,
                      'Review decisions must cover every supplied claim exactly once', collection='decisions')
    audit={a['claim_id']:a for a in (audits or [])}
    selectors={v['excerpt_id']:v['evidence_id'] for v in basis_selectors(evidence)}
    for d in parsed:
        row=rows[d.claim_id]
        expected_version = debate['claim_versions'].get(d.claim_id)
        if d.claim_revision != expected_version or d.evidence_revision != debate['evidence_revision']:
            raise ItemValidationError(
                f'Review decision references a stale claim or evidence revision for {d.claim_id}. '
                f'Use claim_revision={expected_version}, evidence_revision={debate["evidence_revision"]}.',
                'decisions', [d.claim_id])
        if len(set(d.issue_ids))!=len(d.issue_ids) or any(i not in issues or issues[i]['claim_id']!=d.claim_id for i in d.issue_ids):
            linked = [i for i,v in issues.items() if v['claim_id'] == d.claim_id]
            raise ItemValidationError(
                f'Review decision references an unknown, duplicate or different-target issue for {d.claim_id}. '
                f'Existing issue_ids for this claim={linked}. Any new issue must be defined on this claim.',
                'decisions', [d.claim_id], repair_issue_links=True)
        opened=[i for i in issues.values() if i['claim_id']==d.claim_id and i['status']=='open']
        if {i['issue_id'] for i in opened}-set(d.issue_ids):
            raise ValueError('Decision must address every open issue on its target')
        blockers=[i for i in opened if i['severity'] in {'MAJOR','CRITICAL'}]
        for b in d.basis:
            if b.evidence_id not in evidence or (b.excerpt_id is not None and selectors.get(b.excerpt_id)!=b.evidence_id) or (
                    b.quote is not None and _compact(b.quote) not in _compact(evidence_text(evidence[b.evidence_id]))):
                available=[v for v in basis_selectors(evidence) if v['evidence_id']==b.evidence_id]
                raise ItemValidationError('Decision basis must quote the actually visible evidence; claim_id='+repr(d.claim_id)
                    +', assessment='+repr(d.assessment)+', action='+repr(d.action)
                    +', evidence_id='+repr(b.evidence_id)+', supplied_excerpt_id='+repr(b.excerpt_id)
                    +'; current_basis_selectors='+repr(available)
                    +'; visible_evidence_ids='+repr(sorted(evidence))
                    +'. Copy the matching current selector after checking its actual content; keep the substantive assessment and relation under review.',
                    'decisions',[d.claim_id])
        if bool(row.get('withdrawn'))!=(d.assessment=='withdrawn'):
            raise ValueError('Decision withdrawal status differs from the actual claim record')
        if d.action=='accept':
            if blockers:
                raise ValueError('Cannot accept a claim with unresolved major issues')
            a=audit.get(d.claim_id)
            if a and not all(a[k] for k in ('grounded','cited_sources_support','qualification_correct')):
                raise ValueError('Accept decision contradicts the per-claim audit')
        elif not blockers:
            raise ItemValidationError('Non-accept decision needs a concrete open major issue; claim_id='+repr(d.claim_id)
                +', assessment='+repr(d.assessment)+', action='+repr(d.action)
                +', issue_ids='+repr(d.issue_ids)
                +'; actual_open_issues='+repr([dict(issue_id=i['issue_id'],severity=i['severity']) for i in opened])
                +'. If a real major defect exists, return its concrete same-target open MAJOR/CRITICAL issue with required evidence and release criteria. '
                  'A MINOR reminder alone is insufficient. Reassess the whole claim; never switch to accept merely to satisfy this contract.',
                  'decisions',[d.claim_id])
        if d.assessment in {'contradicted','scope_mismatch','reasoning_error'}:
            if len(d.claim_excerpt)<8 or _compact(d.claim_excerpt) not in _compact(row['text']):
                raise ItemValidationError('Error diagnosis must identify the actual claim assertion: claim_id='+repr(d.claim_id)
                    +', assessment='+repr(d.assessment)+', action='+repr(d.action)
                    +', actual_claim_excerpt='+repr(d.claim_excerpt)+', actual_length='+str(len(d.claim_excerpt))
                    +'; minimum_length=8 characters; copy a contiguous excerpt from the actual supplied claim text: '
                    +repr(row['text'][:1000])+'. Preserve literal field templates in that text. '
                    'Keep the genuine diagnosis and its open issue; never change to accept merely to satisfy this check.',
                    'decisions',[d.claim_id])
        if d.assessment=='contradicted' and not any(b.relation=='contradicts' for b in d.basis):
            raise ValueError('Contradiction needs an explicit source basis, not confidence alone')
        if d.assessment=='scope_mismatch' and not d.basis:
            raise ValueError('Scope mismatch needs an explicit source basis')
        if d.assessment=='reasoning_error' and len(d.inference_error.strip())<12:
            raise ValueError('Reasoning error needs a concrete invalid inference explanation')
        if d.action=='search':
            if not d.search or set(d.search.perspectives)!={'support','counterevidence','limits'}:
                raise ValueError('Search needs a neutral discriminating question and all perspectives')
            if d.claim_id=='REPORT' or not blockers or any(i.get('gap_type')!='literature' for i in blockers):
                raise ValueError('Repair conflicting/non-literature issues on this claim before searching')
        elif d.search is not None:
            raise ValueError('Only search actions may carry a pending retrieval request')
    return [d.model_dump() for d in parsed]


def record_decisions(debate, decisions, *, phase):
    from .targeted import fingerprint
    values=copy.deepcopy(decisions)
    debate['review_decision_protocol']=PROTOCOL
    debate['review_decisions']=values
    entry=dict(round=(debate['count']+1)//2,phase=phase,
        claims_sha256=fingerprint(debate['claims']),evidence_revision=debate['evidence_revision'],decisions=values)
    history=copy.deepcopy(debate.get('decision_history',[]))
    history.append(entry)
    debate['decision_history']=history


def decision_context(decisions):
    """Past diagnoses are not extra source passages outside the visible budget."""
    result=copy.deepcopy(decisions)
    for value in result:
        value['basis']=[{'evidence_id':b['evidence_id'],'relation':b['relation']} for b in value.get('basis',[])]
    return result


def decision_targets(debate):
    """No fallback from missing/stale v2 decisions to a literature gap label."""
    values=debate.get('review_decisions',[])
    current={c['claim_id']:c for c in debate.get('claims',[]) if not c.get('withdrawn')}
    revision=debate.get('evidence_revision')
    if any(i['claim_id']=='REPORT' and i['status']=='open' and i['severity'] in {'MAJOR','CRITICAL'}
           for i in debate.get('issues',[])):
        return {}
    result={}
    for d in values:
        cid=d['claim_id']
        if (cid in current and d['action']=='search' and d['assessment']=='unverified' and d.get('search')
                and d['claim_revision']==debate.get('claim_versions',{}).get(cid)
                and d['evidence_revision']==revision):
            blockers=[i for i in debate.get('issues',[]) if i['claim_id']==cid and i['status']=='open'
                      and i['severity'] in {'MAJOR','CRITICAL'}]
            if blockers and all(i.get('gap_type')=='literature' for i in blockers):result[cid]=d
    return result
