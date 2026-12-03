"""Review completion comes from validated records, never concession words."""


def detect_convergence(debate_state, threshold=0.6):
    d = debate_state or {}
    if d.get("execution_failed") or not d.get("last_review_ok"):
        return False
    from .targeted import fingerprint
    if d.get('reviewed_claims_sha256') and d['reviewed_claims_sha256'] != fingerprint(d.get('claims', [])):
        return False
    if d.get('reviewed_evidence_revision') and d['reviewed_evidence_revision'] != d.get('evidence_revision'):
        return False
    claims = {c["claim_id"] for c in d.get("claims", [])}
    if not claims or set(d.get("reviewed_claim_ids", [])) != claims:
        return False
    return not any(i.get("status") != "resolved" and i.get("severity") in {"CRITICAL", "MAJOR"}
                   for i in d.get("issues", []))


def should_end_debate_early(state, max_rounds):
    d = state.get("debate_state") or {}
    return bool(d.get("execution_failed") or d.get("count", 0) >= 2 * max_rounds
                or detect_convergence(d))
