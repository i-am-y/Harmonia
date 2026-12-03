from __future__ import annotations

from typing import Literal
from pydantic import BaseModel, ConfigDict, Field, RootModel
from ..science.l1_contract import ModelChoice
from ..graph.review_decisions import ReviewDecision


class Strict(BaseModel):
    model_config = ConfigDict(extra='forbid')


class Sample(Strict):
    name: str = Field(min_length=1, max_length=160)
    composition: str = Field(default='', max_length=500)
    batch: str = Field(default='', max_length=120)
    treatment: str = Field(default='', max_length=1000)
    absorber: str = Field(default='Co', pattern=r'^[A-Z][a-z]?$')
    edge: Literal['K', 'L1', 'L2', 'L3'] = 'K'
    synthesis: str = Field(default='', max_length=12000)
    conditions: str = Field(default='', max_length=12000)
    controls: str = Field(default='', max_length=3000)
    question: str = Field(min_length=1, max_length=12000)
    scenario_kind: Literal['user_experiment', 'reference_demonstration', 'simulated_context'] = 'user_experiment'
    data_kind: Literal['auto', 'mu', 'chi'] = 'auto'
    energy_unit: Literal['auto', 'eV', 'keV'] = 'auto'
    energy_col: int = Field(default=0, ge=0, le=100)
    mu_col: int = Field(default=-1, ge=-1, le=100)
    mu_mode: Literal['direct', 'trans', 'fluo'] = 'direct'


class Fact(Strict):
    text: str = Field(min_length=1, max_length=1500)
    source_ids: list[str] = Field(min_length=1, max_length=8)
    qualification: Literal['user_supplied', 'confirmed_numeric', 'qualitative_image', 'estimated', 'unknown']
    location: str = Field(max_length=300)


class Summary(Strict):
    overview: str = Field(max_length=3000)
    facts: list[Fact] = Field(max_length=60)
    missing_information: list[str] = Field(max_length=20)


class SummaryConfirmation(Strict):
    summary: Summary
    based_on_input_hash: str


class FitOptions(Strict):
    model_id: ModelChoice | None = None
    kmin: float | None = Field(default=None, ge=0, le=30)
    kmax: float | None = Field(default=None, gt=0, le=30)
    rmin: float | None = Field(default=None, ge=0, le=10)
    rmax: float | None = Field(default=None, gt=0, le=10)
    kweight: int = Field(default=2, ge=0, le=3)
    rbkg: float = Field(default=0.8, gt=0, le=3)
    compare_candidates: bool = False


class StartRun(Strict):
    options: FitOptions = Field(default_factory=FitOptions)
    reuse_run_id: str | None = Field(default=None, pattern=r'^run_[a-f0-9]{16}$')
    supplement_enabled: bool | None = None
    remote_fit_id: str | None = Field(default=None, pattern=r'^remote_[a-f0-9]{16}$')


class PassageJudgment(Strict):
    passage_id: str
    grade: Literal['direct_support', 'valid_analogy', 'background', 'unverifiable']
    polarity: Literal['supports', 'challenges', 'neutral']
    source_segment_ids: list[str] = Field(max_length=3)
    supported_claim: str = Field(max_length=500)
    shared_conditions: str = Field(max_length=400)
    transfer_limits: str = Field(max_length=500)


class Selection(Strict):
    task_kind: Literal['methodology', 'input_fact_request', 'exact_current_measurement']
    decline_unprovided_current_measurement: bool
    task_basis: str = Field(max_length=700)
    judgments: list[PassageJudgment] = Field(max_length=30)
    selected_passage_ids: list[str] = Field(max_length=15)


class Claim(Strict):
    claim_id: str = Field(default='', max_length=64, pattern=r'^([A-Za-z][A-Za-z0-9_-]{0,63})?$')
    text: str = Field(min_length=1, max_length=1800)
    evidence_ids: list[str] = Field(min_length=1, max_length=8)
    level: Literal['observation', 'literature', 'analogy', 'hypothesis', 'recommendation', 'limitation']
    withdrawn: bool = False


class Section(Strict):
    heading: str = Field(max_length=100)
    claims: list[Claim] = Field(min_length=1, max_length=12)


class IssueResponse(Strict):
    issue_id: str
    action: Literal['revise', 'withdraw', 'retain_hypothesis', 'retain_gap', 'reuse_evidence']
    change_reason: str = Field(min_length=1, max_length=700)
    remaining_limits: str = Field(max_length=700)


class Report(Strict):
    title: str = Field(min_length=1, max_length=180)
    findings: list[Claim] = Field(min_length=2, max_length=4)
    sections: list[Section] = Field(min_length=4, max_length=7)
    issue_responses: list[IssueResponse] = Field(default_factory=list, max_length=40)


class ReportRevision(Strict):
    claims: list[Claim] = Field(max_length=40)
    issue_responses: list[IssueResponse] = Field(max_length=40)


class SupplementRevision(RootModel[ReportRevision | Report]):
    """Accept focused patches and fully valid legacy report responses."""


class ClaimReview(Strict):
    claim_id: str
    grounded: bool
    cited_sources_support: bool
    qualification_correct: bool
    reason: str = Field(max_length=700)


class ReviewIssue(Strict):
    severity: Literal['blocking','major','minor']
    scope: str = Field(max_length=150)
    reason: str = Field(max_length=1000)
    correction: str = Field(max_length=1000)


class Review(Strict):
    ready_for_reader: bool
    specimen_identity_consistent: bool
    numeric_scope_consistent: bool
    claims: list[ClaimReview]
    issues: list[ReviewIssue] = Field(max_length=30)


class DebateIssue(Strict):
    issue_id: str = Field(pattern=r'^[A-Za-z][A-Za-z0-9_-]{0,63}$')
    claim_id: str
    claim_revision: int = Field(ge=1)
    gap_type: Literal['literature','existing_evidence','sample_experiment','fit_qualification','wording']
    severity: Literal['CRITICAL','MAJOR','MINOR']
    description: str = Field(min_length=1, max_length=900)
    evidence_ids: list[str] = Field(max_length=10)
    needed_evidence: str = Field(min_length=1, max_length=700)
    resolution_criterion: str = Field(min_length=1, max_length=700)
    status: Literal['open','resolved']


class DebateIssueUpdate(Strict):
    issue_id: str
    claim_revision: int = Field(ge=1)
    status: Literal['open','resolved']
    description: str = Field(min_length=1, max_length=900)
    evidence_ids: list[str] = Field(max_length=10)


class EvidenceQuestionUpdate(Strict):
    question_id: str
    action: Literal['rebind', 'out_of_scope']
    issue_id: str | None = None
    reason: str = Field(min_length=12, max_length=500)


class DebateReview(Strict):
    decisions: list[ReviewDecision]
    reviewed_claim_ids: list[str]
    specimen_identity_consistent: bool
    numeric_scope_consistent: bool
    claims: list[ClaimReview]
    issues: list[DebateIssue] = Field(max_length=40)
    issue_updates: list[DebateIssueUpdate] = Field(default_factory=list,max_length=40)
    question_updates: list[EvidenceQuestionUpdate] = Field(default_factory=list, max_length=40)


class FinalSourceReview(Review):
    decisions: list[ReviewDecision]
    debate_issues: list[DebateIssue] = Field(default_factory=list, max_length=40)
    existing_gap_ids: list[str] = Field(default_factory=list,max_length=40)
    question_updates: list[EvidenceQuestionUpdate] = Field(default_factory=list, max_length=40)


def claims(report):
    obj = report.model_dump() if isinstance(report, BaseModel) else report
    rows = [dict(c, claim_id=c.get('claim_id') or f'finding_{i+1}', section='主要发现', section_index=-1)
            for i, c in enumerate(obj['findings'])]
    for i, section in enumerate(obj['sections']):
        rows.extend(dict(c, claim_id=c.get('claim_id') or f'section_{i+1}_{j+1}', section=section['heading'], section_index=i)
                    for j, c in enumerate(section['claims']))
    return rows
