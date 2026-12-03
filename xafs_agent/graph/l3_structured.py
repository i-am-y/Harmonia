"""Structured debate with explicit execution and unresolved-issue states."""
import json
from langchain_core.prompts import ChatPromptTemplate
from langchain_core.messages import SystemMessage
from langgraph.graph import END
from ..prompts.debate import build_proposer_prompt, build_challenger_prompt, build_synthesizer_prompt
from .debate_convergence import detect_convergence, should_end_debate_early
from .evidence import (Proposal, DecisionReview as Review, Synthesis, evidence_for, render_evidence,
                       validate_claims, validate_review, mandatory_appendix, Claim,
                       report_contract, audit_report_references, render_claim, review_reference_identifiers)
from .runtime import invoke_checked
from .report_scope import SCOPE_INSTRUCTION, render_scope
from .targeted import (EvidencePolicy, fingerprint, invalidate_review, mark_reviewed,
                       update_claim_versions, validate_issue_detail, next_step, converged,apply_issue_updates)
from .review_decisions import PROTOCOL,DECISION_INSTRUCTION,validate_decisions,record_decisions,decision_context,basis_selectors,decision_scope


def _debate(state):
    return {"history": "", "proposer_history": "", "challenger_history": "",
            "count": 0, "current_speaker": "Proposer", "claims": [], "issues": [],
            "last_review_ok": False, "reviewed_claim_ids": [], "execution_failed": False,
            **(state.get("debate_state") or {}),'review_decision_protocol':PROTOCOL}


def _template(system, schema):
    report_instruction = (
        "Put any requested Markdown only in the report field. "
        if "report" in schema.model_fields
        else "Do not add a report field or any prose outside the JSON object. "
    )
    numeric_instruction = (
        "This is a qualitative review with no quantities or source_quotes arrays. "
        "In report and issue prose use exact complete claim/issue ids and native field names. "
        "Do not transcribe measurement, rank or window values, counts of claims/issues, "
        "or slash-shortened indexed names. Do not add {qN}/{sN} placeholders to a Review. "
        "The host records counts and renders bound values separately; explain the evidence and its scope qualitatively. "
        "Every new issue, including MINOR, still needs its actual target, requested evidence and resolution criterion. "
        "Keep acknowledgements and already-qualified reminders in report instead of inventing an actionable issue. "
        if 'decisions' in schema.model_fields else
        "Use bound field references and {q0} placeholders for numeric fitted assertions. "
    )
    contract = ("\nOUTPUT CONTRACT: Return only JSON matching the schema. "
                + report_instruction + "Use only AUTHORITATIVE EVIDENCE ids. " + numeric_instruction +
                "Every quantity.evidence_id must also appear in its parent claim.evidence_ids. "
                "If coordination_number is not_quotable or an amplitude proxy, do not put it in "
                "quantities; describe only the limitation without promoting it to a measurement. "
                "Keep ids stable. Retain prior claims or mark them withdrawn. Address issue ids "
                "explicitly. Review every claim and all previous issues; only the challenger "
                "can resolve an issue after verifying a changed/withdrawn claim. "
                "Put acknowledgements of already-correct claims in the report, not in new open issues. "
                "An issue must identify an actionable defect in its exact target claim. "
                "Acknowledging a response is not resolution: if that target claim is unchanged, keep the issue open. "
                "Preserve warnings. No quantitative conclusions beyond EXAFS.\n"
                + (report_contract(schema) if schema is not Synthesis else json.dumps(schema.model_json_schema())))
    return ChatPromptTemplate.from_messages([SystemMessage(content=system + SCOPE_INSTRUCTION + contract), ("human", "{task}")])


def _visible_context(state, debate, config):
    policy = EvidencePolicy.from_config(config)
    full = evidence_for(state, archive=True)
    if 'visible_literature_ids' not in debate:
        selected, size = [], 0
        for eid,item in full['items'].items():
            if item['kind'] != 'literature':
                continue
            # A conservative UTF-8 upper bound is safe even without a loaded tokenizer.
            cost = len(item['content'].encode('utf-8'))
            if len(selected) < policy.context_k and size + cost <= policy.context_tokens:
                selected.append(eid)
                size += cost
        debate['visible_literature_ids'] = selected
    bundle = evidence_for({**state, 'debate_state': debate})
    debate['evidence_revision'] = fingerprint({eid:item['content'] for eid,item in bundle['items'].items()})
    return bundle, full


def _prompt_debate(debate):
    # Old source text never re-enters via unbounded conversation history.
    fields = ('count','claims','previous_claims','issues','claim_versions','addressed_issue_ids',
              'supplement_batches','supplement_trace','visible_literature_ids','evidence_revision','review_decisions')
    result={k:debate[k] for k in fields if k in debate}
    result['required_decision_ids']=decision_scope(debate)
    result['conditional_decision_ids']=[]
    if 'review_decisions' in result:result['review_decisions']=decision_context(result['review_decisions'])
    return result


def create_l3_nodes(llm, config, knowledge=None):
    proposer_template = _template(build_proposer_prompt(config.output_language), Proposal)
    challenger_template = _template(build_challenger_prompt(config.output_language)+DECISION_INSTRUCTION, Review)
    synthesizer_template = _template(build_synthesizer_prompt(config.output_language), Synthesis)

    def proposer_node(state):
        d = _debate(state)
        bundle, full = _visible_context(state, d, config)
        task = render_scope(state) + '\n' + render_evidence(bundle) + "\nPrevious debate (not new evidence):\n" + json.dumps(_prompt_debate(d), ensure_ascii=False)
        task += '\nOnly visible evidence may support active claims. If an old source is not visible, revise the claim using visible evidence or retain its exact old record with withdrawn=true. Do not drop old claim ids.'
        task += "\nNon-authoritative L2 interpretation:\n" + (state.get("interpretation_report") or "")
        def check(proposal):
            if not set(proposal.addressed_issue_ids).issubset({i["issue_id"] for i in d["issues"]}):
                raise ValueError("Addressed issue does not exist")
            identifiers=[i['issue_id'] for i in d['issues']]+['Round_'+str(i) for i in range(1,min(config.max_debate_rounds,d['count']//2+1)+1)]
            validate_claims(proposal, full,identifiers=identifiers)
            previous = {c['claim_id']:c for c in d['claims']}
            for c in proposal.claims:
                if not c.withdrawn and set(c.evidence_ids) - set(bundle['items']):
                    raise ValueError('Active claim cites literature not visible in this turn')
                if c.withdrawn:
                    old = previous.get(c.claim_id)
                    if old is None or {**c.model_dump(), 'withdrawn':False} != {**old, 'withdrawn':False}:
                        raise ValueError('Withdrawn claims must preserve the previously validated record')
            if not {c["claim_id"] for c in d["claims"]}.issubset({c.claim_id for c in proposal.claims}):
                raise ValueError("Prior claims must remain or be marked withdrawn")
        value, status = invoke_checked(llm, proposer_template.invoke({"task": task}),
                                       config.structured_retries, Proposal, check)
        invalidate_review(d)
        if value is not None:
            update_claim_versions(d, [c.model_dump() for c in value.claims])
            d["previous_claims"] = d["claims"]
            d["claims"] = [c.model_dump() for c in value.claims]
            d["addressed_issue_ids"] = value.addressed_issue_ids
            report = value.report + "\n" + "\n".join(render_claim(c, full) for c in value.claims)
            d.setdefault('context_history', []).append(dict(role='proposer', round=d['count']//2+1,
                evidence_ids=list(bundle['items']), evidence_revision=d['evidence_revision'],
                claim_sources={c.claim_id:c.evidence_ids for c in value.claims if not c.withdrawn}))
        else:
            d["execution_failed"] = True
            report = "Proposer failed; no scientific proposition accepted."
        entry = f"\n\nProposer (Round {d['count'] // 2 + 1}):\n{report}"
        d.update(history=d["history"] + entry, proposer_history=d["proposer_history"] + entry,
                 count=d["count"] + 1, current_speaker="Challenger")
        return {"debate_state": d, "stage_status": {"L3-proposer": status}}

    def challenger_node(state):
        d = _debate(state)
        bundle, full = _visible_context(state, d, config)
        task = render_scope(state) + '\n' + render_evidence(bundle) + "\nClaims and previous issues:\n" + json.dumps(_prompt_debate(d), ensure_ascii=False)
        task+='\nDecision basis_selectors:\n'+json.dumps(basis_selectors({eid:item['content'] for eid,item in bundle['items'].items()}),ensure_ascii=False)
        task += '\nFor NEW actionable gaps in issues give gap_type, claim_revision (from claim_versions), needed_evidence and resolution_criterion. Existing typed issues must be reviewed through issue_updates only: copy issue_id, give current claim_revision, status, description and evidence_ids. The host preserves their original target, severity, gap type, evidence need and resolution standard; never restate or replace those definitions in issues. Literature can address literature gaps only. Use sample_experiment for missing current-sample measurements, fit_qualification for calibration/fit eligibility, existing_evidence for sources already supplied, and wording for overstatement. Already-qualified reminders are MINOR. Resolve only a changed/withdrawn target with an explicit response.'
        def check(review):
            if review.issue_updates or any(i.get('gap_type','unspecified')!='unspecified' for i in d['issues']):
                from .evidence import Issue
                merged = apply_issue_updates([i.model_dump() for i in review.issues],
                    [i.model_dump() for i in review.issue_updates],d['issues'])
                review.issues = [Issue.model_validate(i) for i in merged]
                review.issue_updates = []
            validate_review(review, d["claims"], d["issues"])
            supplied=[c['claim_id'] for c in d['claims']]+[i['issue_id'] for i in d['issues']]+['Round_'+str(i) for i in range(1,min(config.max_debate_rounds,d['count']//2+1)+1)]
            identifiers = supplied + [i.issue_id for i in review.issues]
            identifiers += review_reference_identifiers(d['claims'],full,identifiers=supplied)
            audit_report_references(review.report, bundle, identifiers=identifiers)
            old = {i["issue_id"]: i for i in d["issues"]}
            previous = {c["claim_id"]: c for c in d.get("previous_claims", [])}
            current = {c["claim_id"]: c for c in d["claims"]}
            for issue in review.issues:
                if (knowledge is not None and hasattr(knowledge,'pin') and issue.gap_type == 'unspecified'):
                    raise ValueError('Verified-RAG debate issues must declare their actionable gap type')
                validate_issue_detail(issue.model_dump(), d['claims'], d.get('claim_versions', {}))
                audit_report_references(issue.description, bundle, identifiers=identifiers)
                if any(e not in bundle["items"] for e in issue.evidence_ids):
                    raise ValueError("Unknown review evidence id")
                if issue.issue_id in old and old[issue.issue_id]["status"] == "open":
                    if issue.severity != old[issue.issue_id]["severity"]:
                        raise ValueError("Open issues cannot be downgraded")
                    if old[issue.issue_id].get('gap_type','unspecified') != 'unspecified' and any(
                            old[issue.issue_id].get(k) != getattr(issue,k) for k in
                            ('gap_type','needed_evidence','resolution_criterion')):
                        raise ValueError('Open gap type and resolution standard must remain stable')
                    if issue.status == "resolved" and (
                            issue.issue_id not in d.get("addressed_issue_ids", []) or
                            previous.get(issue.claim_id) == current.get(issue.claim_id)):
                        raise ValueError("Resolution needs a changed/withdrawn claim and explicit response: issue "+repr(issue.issue_id)
                            +" targets "+repr(issue.claim_id)+". Keep it open unless that exact claim changes/is withdrawn and the proposer lists this issue in addressed_issue_ids.")
            all_issues={i['issue_id']:i for i in d['issues']}
            all_issues.update({i.issue_id:i.model_dump() for i in review.issues})
            validate_decisions([v.model_dump() for v in review.decisions],
                {**d,'issues':list(all_issues.values())},
                {eid:item['content'] for eid,item in bundle['items'].items()})
        value, status = invoke_checked(llm, challenger_template.invoke({"task": task}),
                                       config.structured_retries, Review, check)
        if value is not None:
            issues = {i["issue_id"]: i for i in d["issues"]}
            issues.update({i.issue_id: i.model_dump() for i in value.issues})
            d.update(issues=list(issues.values()), reviewed_claim_ids=value.reviewed_claim_ids,
                     last_review_ok=True)
            record_decisions(d,[v.model_dump() for v in value.decisions],phase='challenger')
            mark_reviewed(d)
            d.setdefault('context_history', []).append(dict(role='challenger', round=(d['count']+1)//2,
                evidence_ids=list(bundle['items']), evidence_revision=d['evidence_revision'],
                claim_sources={c['claim_id']:c['evidence_ids'] for c in d['claims'] if not c.get('withdrawn')}))
            report = value.report
        else:
            d.update(execution_failed=True, last_review_ok=False)
            report = "Challenger failed; review is incomplete."
        entry = f"\n\nChallenger (Round {(d['count'] + 1) // 2}):\n{report}"
        d.update(history=d["history"] + entry, challenger_history=d["challenger_history"] + entry,
                 count=d["count"] + 1, current_speaker="Proposer")
        return {"debate_state": d, "stage_status": {"L3-challenger": status}}

    def synthesizer_node(state):
        # The model adjudicates existing claim IDs; code renders the actual facts.
        d = _debate(state)
        bundle, full = _visible_context(state, d, config)
        # Recheck persisted/externally supplied claims rather than trusting an
        # old review flag from a checkpoint with a different report contract.
        try:
            names=[i['issue_id'] for i in d['issues']]+['Round_'+str(i) for i in range(1,min(config.max_debate_rounds,(d['count']+1)//2)+1)]
            if d["claims"]:
                validate_claims(Proposal(report="Persisted claim revalidation",
                    claims=[Claim.model_validate(c) for c in d["claims"]], addressed_issue_ids=[]), full,identifiers=names)
                if any(set(c['evidence_ids']) - set(bundle['items']) for c in d['claims'] if not c.get('withdrawn')):
                    raise ValueError('Active persisted claim has unavailable evidence')
            for issue in d["issues"]:
                identifiers = [c['claim_id'] for c in d['claims']] + [i['issue_id'] for i in d['issues']]
                identifiers += names + review_reference_identifiers(d['claims'],full,identifiers=names)
                audit_report_references(issue["description"], bundle, identifiers=identifiers)
        except (ValueError, KeyError, TypeError):
            d["execution_failed"] = True
            return {"debate_state": d, "review_status": "incomplete",
                    "final_mechanism": "Review incomplete: persisted claims failed the current evidence contract.",
                    "stage_status": {"L3-synthesizer": {"state": "failed", "reason": "persisted_claim_contract"}}}
        complete = converged(d) and not d.get('supplement_execution_incomplete')
        status = {"state": "ok", "method": "unresolved_record"}
        amendments = set()
        diagnostic_claims = {c["claim_id"] for c in d["claims"] if any(
            q.get("scope", "supported") != "supported" for q in c.get("quantities", []))}
        if complete:
            active = {c["claim_id"] for c in d["claims"] if not c["withdrawn"]}
            open_issues = {i["issue_id"] for i in d["issues"] if i["status"] == "open"}
            def check(value):
                confirmed, amended = set(value.confirmed_claim_ids), set(value.amended_claim_ids)
                if confirmed & amended or confirmed | amended != active:
                    raise ValueError("Synthesis must classify exactly the active reviewed claims")
                if confirmed & diagnostic_claims:
                    raise ValueError("diagnostic/reference claims cannot be confirmed as measured conclusions")
                if set(value.unresolved_issue_ids) != open_issues:
                    raise ValueError("Synthesis must preserve every unresolved issue")
            task = (render_evidence(bundle)
                    + "\nCLASSIFICATION SETS (copy these ids exactly; do not infer status from issue prose):\n"
                    + json.dumps({"active_claim_ids": sorted(active),
                                  "open_issue_ids": sorted(open_issues),
                                  "diagnostic_claim_ids": sorted(diagnostic_claims)}, ensure_ascii=False)
                    + "\nEvery active claim id must appear exactly once across confirmed_claim_ids "
                      "and amended_claim_ids. unresolved_issue_ids must equal open_issue_ids exactly."
                    + " Diagnostic/reference claims must be amended, never confirmed as measured conclusions."
                    + "\nReviewed debate:\n" + json.dumps(_prompt_debate(d), ensure_ascii=False))
            value, status = invoke_checked(llm, synthesizer_template.invoke({"task": task}),
                                           config.structured_retries, Synthesis, check)
            if value is None:
                complete = False
                d["execution_failed"] = True
            else:
                amendments = set(value.amended_claim_ids)
        review_status = "complete" if complete else "incomplete" if d["execution_failed"] or d.get('supplement_execution_incomplete') else "unresolved"
        only_diagnostics = bool(d["claims"]) and all(c["claim_id"] in diagnostic_claims for c in d["claims"] if not c["withdrawn"])
        lines = ["## Reviewed diagnostics — no measured conclusion" if complete and only_diagnostics else
                 "## Confirmed conclusions (within supplied graded evidence)" if complete else
                 "## Unresolved — review incomplete or open concerns"]
        for claim in d["claims"]:
            label = "withdrawn" if claim["withdrawn"] else "diagnostic only, not measured" if claim["claim_id"] in diagnostic_claims else "amended" if claim["claim_id"] in amendments else "reviewed" if complete else "unconfirmed"
            lines.append(f"- {claim['claim_id']} [{claim['level']}] [{label}]: " +
                         render_claim(Claim.model_validate(claim), full))
        for issue in d["issues"]:
            lines.append(f"- {issue['issue_id']} {issue['severity']} {issue['status']}: {issue['description']}")
        if not complete:
            lines.append("Review completion was not established; these propositions are not confirmed.")
        return {"final_mechanism": "\n".join(lines) + mandatory_appendix(bundle),
                'debate_state': d,
                "review_status": review_status,
                "stage_status": {"L3-synthesizer": status}}
    return proposer_node, challenger_node, synthesizer_node


def route_after_l2(state):
    if (state.get("exafs_fit_data") is None or state.get("fit_verdict") not in {"good", "acceptable", "caveat"}
            or state.get("stage_status", {}).get("L2", {}).get("state") == "failed"):
        return END
    return "Mechanism Proposer"


def route_debate(state, max_rounds=3, policy=None):
    d = _debate(state)
    step = next_step(d, policy or EvidencePolicy(max_rounds=max_rounds))
    return {'synthesize':'Mechanism Synthesizer','challenge':'Mechanism Challenger',
            'propose':'Mechanism Proposer','supplement':'Targeted Evidence'}[step]
