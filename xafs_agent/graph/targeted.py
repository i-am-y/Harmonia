"""Shared, deterministic policy for bounded claim-specific evidence loops.

Scientific judgments belong to the configured models. This module only enforces
budgets, immutable identities, visibility and the ordering of validated steps.
"""
from __future__ import annotations

import copy
from dataclasses import dataclass
import hashlib
import json


def fingerprint(value):
    return hashlib.sha256(json.dumps(value, sort_keys=True, ensure_ascii=False,
                                    allow_nan=False).encode()).hexdigest()


@dataclass(frozen=True)
class EvidencePolicy:
    max_rounds: int = 3
    enabled: bool = True
    max_batches: int = 2
    max_queries: int = 3
    lane_k: int = 10
    pool_k: int = 30
    new_k: int = 5
    context_k: int = 15
    context_tokens: int = 8000

    def __post_init__(self):
        if type(self.enabled) is not bool:
            raise ValueError('enabled must be a boolean')
        limits = {'max_rounds': 3, 'max_batches': 2, 'max_queries': 3,
                  'lane_k': 10, 'pool_k': 30, 'new_k': 5, 'context_k': 15}
        for name, maximum in limits.items():
            value = getattr(self, name)
            if type(value) is not int or not 1 <= value <= maximum:
                raise ValueError(f'{name} must be an integer in 1..{maximum}')
        if type(self.context_tokens) is not int or self.context_tokens < 256:
            raise ValueError('context_tokens must be an integer >=256')

    @classmethod
    def from_config(cls, config, **overrides):
        values = dict(max_rounds=config.max_debate_rounds,
            enabled=getattr(config, 'l3_supplement_enabled', True),
            max_batches=getattr(config, 'l3_supplement_batches', 2),
            max_queries=getattr(config, 'l3_supplement_queries', 3),
            lane_k=getattr(config, 'l3_supplement_lane_k', 10),
            pool_k=getattr(config, 'l3_supplement_pool_k', 30),
            new_k=getattr(config, 'l3_supplement_new_k', 5),
            context_tokens=min(getattr(config, 'kb_context_tokens', 8000), 8000))
        return cls(**(values | overrides))


def issue_signature(issue):
    # A response cannot obtain a fresh budget merely by renaming the issue.
    return fingerprint({k: issue.get(k) for k in
                        ('claim_id', 'claim_revision', 'gap_type', 'needed_evidence', 'resolution_criterion')})


def retrievable_issues(debate):
    exhausted = set(debate.get('exhausted_gaps', []))
    candidates = [i for i in debate.get('issues', [])
            if i.get('status') == 'open' and str(i.get('severity')).upper() not in {'MINOR'}
            and i.get('claim_id') != 'REPORT'
            and i.get('gap_type') == 'literature' and i.get('needed_evidence')
            and i.get('resolution_criterion') and issue_signature(i) not in exhausted]
    if debate.get('review_decision_protocol'):
        from .review_decisions import decision_targets
        targets=decision_targets(debate)
        return [dict(i,review_decision=copy.deepcopy(targets[i['claim_id']])) for i in candidates
                if i['claim_id'] in targets and i['issue_id'] in targets[i['claim_id']]['issue_ids']
                and i['claim_revision']==targets[i['claim_id']]['claim_revision']]
    return candidates


def converged(debate):
    from .debate_convergence import detect_convergence
    if debate.get('reviewed_claims_sha256') and debate['reviewed_claims_sha256'] != fingerprint(debate.get('claims', [])):
        return False
    if debate.get('reviewed_evidence_revision') and debate['reviewed_evidence_revision'] != debate.get('evidence_revision'):
        return False
    return detect_convergence(debate)


def next_step(debate, policy):
    if (debate.get('execution_failed') or debate.get('count', 0) >= 2 * policy.max_rounds
            or converged(debate)):
        return 'synthesize'
    if str(debate.get('current_speaker', 'Proposer')).startswith('Challenger'):
        return 'challenge'
    if (debate.get('count', 0) > 0 and policy.enabled
            and debate.get('supplement_batches', 0) < policy.max_batches
            and not debate.get('supplement_stopped') and retrievable_issues(debate)):
        return 'supplement'
    return 'propose'


def invalidate_review(debate):
    debate.update(last_review_ok=False, reviewed_claim_ids=[],
                  reviewed_claims_sha256=None, reviewed_evidence_revision=None)


def mark_reviewed(debate):
    debate.update(last_review_ok=True, reviewed_claims_sha256=fingerprint(debate.get('claims', [])),
                  reviewed_evidence_revision=debate.get('evidence_revision'))


def update_claim_versions(debate, rows):
    previous = {c['claim_id']: c for c in debate.get('claims', [])}
    versions = dict(debate.get('claim_versions', {}))
    for row in rows:
        cid = row['claim_id']
        versions[cid] = versions.get(cid, 0) + int(semantic_claim(previous.get(cid)) != semantic_claim(row))
    debate['claim_versions'] = versions


def semantic_claim(claim):
    if claim is None:return None
    return {k:v for k,v in claim.items() if k not in {'section','section_index'}}


def validate_issue_detail(issue, claims, versions):
    """Legacy unspecified issues remain non-retrievable; new gaps are actionable."""
    if issue.get('gap_type', 'unspecified') == 'unspecified':
        return
    cid = issue['claim_id']
    if cid not in {c['claim_id'] for c in claims}:
        raise ValueError('Evidence gap references an unknown claim')
    if issue.get('status') == 'open' and issue.get('claim_revision') != versions.get(cid):
        raise ValueError('Evidence gap must name the current claim revision')
    if not issue.get('needed_evidence') or not issue.get('resolution_criterion'):
        raise ValueError('Evidence gap needs requested evidence and a resolution criterion')


def apply_issue_updates(new_issues, updates, previous_issues, require_all=True):
    """Only host-owned definitions carry scope/severity/criteria between reviews."""
    old = {i['issue_id']:copy.deepcopy(i) for i in previous_issues}
    fresh = {i['issue_id']:copy.deepcopy(i) for i in new_issues}
    decisions = {i['issue_id']:i for i in updates}
    if len(fresh)!=len(new_issues) or len(decisions)!=len(updates):
        raise ValueError('Duplicate issue identifiers')
    if set(fresh)&set(old):
        raise ValueError('Existing issues must use issue_updates; their definitions are host-owned')
    if set(decisions)-set(old) or set(fresh)&set(decisions):
        raise ValueError('Issue update references an unknown or duplicate issue')
    if require_all and set(decisions)!=set(old):
        raise ValueError('Every previous issue must receive one explicit issue_update')
    for identifier, decision in decisions.items():
        if old[identifier]['status']=='resolved' and decision['status']!='resolved':
            raise ValueError('A new defect needs a new issue id; do not reopen an old resolution silently')
        old[identifier].update({k:copy.deepcopy(decision[k]) for k in
                               ('claim_revision','status','description','evidence_ids')})
    old.update(fresh)
    return list(old.values())


def add_cards(archive, cards):
    result = copy.deepcopy(archive)
    chunks = {c['chunk_id']: c for c in result.values() if c.get('chunk_id')}
    added = []
    for card in cards:
        cid = card.get('chunk_id')
        if not cid:
            raise ValueError('Supplemental literature must retain its chunk identity')
        if cid in chunks:
            old = chunks[cid]
            if (old.get('text') != card.get('text') or
                    old.get('source_sha256') != card.get('source_sha256')):
                raise ValueError('Existing chunk identity changed during debate')
            continue
        identifier = f'E{1 + max((int(k[1:]) for k in result if k.startswith("E") and k[1:].isdigit()), default=0):02d}'
        value = copy.deepcopy(card)
        value['id'] = identifier
        result[identifier] = value
        chunks[cid] = value
        added.append(identifier)
    return result, added


def select_context(archive, claims, issues, new_ids, policy, token_count, render=None):
    """Prioritize disputed old evidence and new findings; do not append history text."""
    disputed = {i['claim_id'] for i in issues if i.get('status') == 'open'}
    cited = [e for c in claims if not c.get('withdrawn') for e in c.get('evidence_ids', [])]
    critical = [e for c in claims if c['claim_id'] in disputed for e in c.get('evidence_ids', [])]
    reserve = min(len(new_ids), policy.new_k, policy.context_k)
    priority = list(dict.fromkeys([*critical[:policy.context_k-reserve], *new_ids, *critical, *cited, *archive]))
    selected, text = [], ''
    seen_chunks = set()
    for eid in priority:
        card = archive.get(eid)
        if not card or card.get('kind') != 'literature':
            continue
        if card.get('chunk_id') in seen_chunks:
            continue
        candidate = text + '\n\n' + (render(card) if render else card['text'])
        if len(selected) >= policy.context_k or token_count(candidate) > policy.context_tokens:
            continue
        selected.append(eid)
        text = candidate
        seen_chunks.add(card.get('chunk_id'))
    return selected
