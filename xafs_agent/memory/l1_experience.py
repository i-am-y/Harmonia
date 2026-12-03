"""Reviewed, versioned L1 experience in the Harmonia SQLite memory database."""
from __future__ import annotations

import hashlib
import json
from pathlib import Path
import re
import sqlite3
import time
import unicodedata

from .l1_archive import EvidenceRef, exact_summary, file_digest, json_text, same_spectrum
from .store import ExperienceStore


SCHEMA = """
CREATE TABLE IF NOT EXISTS l1_experience_versions (
    lesson TEXT NOT NULL,
    version INTEGER NOT NULL,
    card TEXT NOT NULL,
    status TEXT NOT NULL CHECK (status IN ('pending','approved','superseded','withdrawn')),
    review TEXT,
    PRIMARY KEY (lesson, version)
);
CREATE UNIQUE INDEX IF NOT EXISTS l1_current_experience
    ON l1_experience_versions(lesson) WHERE status = 'approved';
CREATE TABLE IF NOT EXISTS l1_experience_reviews (
    id INTEGER PRIMARY KEY,
    lesson TEXT NOT NULL,
    version INTEGER NOT NULL,
    reviewed_at REAL NOT NULL,
    decision TEXT NOT NULL,
    reviewer TEXT NOT NULL,
    reason TEXT NOT NULL
);
"""


def material_key(value):
    return " ".join(unicodedata.normalize("NFKC", value or "").casefold().split())


def policy_id(config) -> str:
    science = Path(__file__).resolve().parents[1] / "science"
    files = ("gate.py", "scientific_quality.py", "scientific_protocol.py", "bounded_scoring.py")
    # The engine adds the requested quantities before building the fitting graph.
    from ..science.l1_contract import validate_requested_quantities
    options = dict(config.scientific_options)
    options["requested_quantities"] = list(validate_requested_quantities(
        options.get("requested_quantities", ("bond_length",))))
    policy = [config.fit_protocol, options,
              {name: file_digest(science / name) for name in files if (science / name).is_file()}]
    return hashlib.sha256(json_text(policy).encode()).hexdigest()


def matched_trigger(card, observed):
    return sorted(set(card["trigger_codes"]) & observed)


def ref_from_card(card, run_id, fit_id):
    for row in card["sources"]:
        if row["run_id"] == run_id and row["fit_id"] == fit_id:
            return EvidenceRef.from_dict(row)
    raise KeyError("The requested trial is not bound to this card")


def card_summary_md(card):
    observations = card["review"]["observations"]
    return (
        f"## {card['id']} summary\n"
        f"Applies to: {card['applicability']}\n"
        f"Observed trigger: {card['trigger']}\n"
        f"Candidate action: {card['suggestion']}\n"
        f"Limits: {card['boundary']}\n"
        f"Reviewed by {card['review']['reviewer']}.\n"
        "Historical tool outcomes and current gate rechecks "
        f"(run_id, fit_id and observed numbers): {json_text(observations)}"
    )


def _validate_card(card):
    text_fields = ("domain", "absorber", "edge", "material", "trigger", "applicability", "suggestion", "boundary")
    if any(not isinstance(card.get(k), str) or not card[k].strip() or len(card[k]) > 500 or
           "\n" in card[k] or "\r" in card[k] for k in text_fields):
        raise ValueError("Card text must be explicit and single-line")
    for key in ("material_keys", "trigger_codes"):
        items = card.get(key)
        if not isinstance(items, list) or not items or any(not isinstance(x, str) or not x or
                len(x) > 150 or "\n" in x for x in items):
            raise ValueError(f"Invalid {key}")
    if not re.fullmatch(r"[a-f0-9]{64}", card.get("policy", "")):
        raise ValueError("Missing reference gate policy")
    if not 1 <= len(card.get("sources", ())) <= 3:
        raise ValueError("An experience needs one to three bound attempts")
    identities = {(r["run_id"], r["fit_id"]) for r in card["sources"]}
    if len(identities) != len(card["sources"]):
        raise ValueError("Duplicate experience sources")


def _review_sources(card):
    from ..science.gate import validate_scientific
    observations = []
    for row in card["sources"]:
        ref = EvidenceRef.from_dict(row)
        attempt, fit, archived = ref.read()
        args = fit.get("fit_inputs") or attempt.fit_call["args"]
        if not archived or (args.get("absorber"), args.get("edge")) != (card["absorber"], card["edge"]):
            raise ValueError("Source must have a bound validation and the declared absorber and edge")
        replay = validate_scientific(fit)
        observations.append({
            "run_id": ref.run_id, "fit_id": ref.fit_id, "settings": attempt.settings(),
            "archived": exact_summary(fit, archived),
            "gate_recheck": {
                "verdict": replay["verdict"], "hard_failures": replay["hard_failures"],
                "quantity_supported": replay.get("quantity_eligibility", {}).get("all_supported"),
            },
        })
    return observations


class L1ExperienceStore(ExperienceStore):
    """Lifecycle of source-bound cards. Older legacy entries remain available to their callers."""

    def __init__(self, memory_dir):
        super().__init__(memory_dir)
        with self._connect() as db:
            db.executescript(SCHEMA)

    def _connect(self):
        db = sqlite3.connect(str(self.dir / "memory.db"), timeout=30)
        db.row_factory = sqlite3.Row
        return db

    def submit(self, lesson, card):
        """Create a pending revision and leave the current approval in effect."""
        if not re.fullmatch(r"[a-z0-9][a-z0-9_-]{0,79}", lesson):
            raise ValueError("Invalid experience lesson key")
        _validate_card(card)
        card = {**card, "material_keys": sorted(set(map(material_key, card["material_keys"])))}
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            last = db.execute("SELECT version, card, status FROM l1_experience_versions "
                              "WHERE lesson=? ORDER BY version DESC LIMIT 1", (lesson,)).fetchone()
            if last and last["status"] in {"pending", "approved"} and last["card"] == json_text(card):
                return f"{lesson}@{last['version']}"
            version = last["version"] + 1 if last else 1
            db.execute("INSERT INTO l1_experience_versions VALUES (?,?,?,'pending',NULL)",
                       (lesson, version, json_text(card)))
        return f"{lesson}@{version}"

    def review_card(self, identifier, decision, *, reviewer, reason):
        if decision not in {"approved", "withdrawn"} or not reviewer.strip() or not reason.strip():
            raise ValueError("An explicit review decision, reviewer and reason are required")
        lesson, version_text = identifier.split("@")
        version = int(version_text)
        with self._connect() as db:
            row = db.execute("SELECT * FROM l1_experience_versions WHERE lesson=? AND version=?",
                             (lesson, version)).fetchone()
        if row is None:
            raise KeyError(identifier)
        allowed = {"pending"} if decision == "approved" else {"approved", "pending"}
        if row["status"] not in allowed:
            raise ValueError("Review cannot reopen a superseded or withdrawn version")
        observations = _review_sources(json.loads(row["card"])) if decision == "approved" else []
        when = time.time()
        review = dict(reviewer=reviewer, reason=reason, time=when, observations=observations)
        with self._connect() as db:
            db.execute("BEGIN IMMEDIATE")
            current = db.execute("SELECT status FROM l1_experience_versions WHERE lesson=? AND version=?",
                                 (lesson, version)).fetchone()
            if current is None or current["status"] != row["status"]:
                raise ValueError("Experience was reviewed concurrently")
            if decision == "approved":
                newer = db.execute("SELECT 1 FROM l1_experience_reviews WHERE lesson=? AND version>? "
                                   "AND decision='approved'", (lesson, version)).fetchone()
                if newer:
                    raise ValueError("A newer experience was already approved")
                db.execute("UPDATE l1_experience_versions SET status='superseded' "
                           "WHERE lesson=? AND version<? AND status IN ('approved','pending')",
                           (lesson, version))
            db.execute("UPDATE l1_experience_versions SET status=?, review=? WHERE lesson=? AND version=?",
                       (decision, json_text(review), lesson, version))
            db.execute("INSERT INTO l1_experience_reviews(lesson,version,reviewed_at,decision,reviewer,reason)"
                       " VALUES (?,?,?,?,?,?)", (lesson, version, when, decision, reviewer, reason))
        return review

    def card_status(self):
        with self._connect() as db:
            return [{"id": f"{row['lesson']}@{row['version']}", "status": row["status"],
                     "card": json.loads(row["card"]),
                     "review": json.loads(row["review"]) if row["review"] else None}
                    for row in db.execute("SELECT * FROM l1_experience_versions ORDER BY lesson,version")]

    def freeze(self, scope, current_spectrum, policy):
        """Material- and edge-scoped snapshot of the committed approving revisions."""
        with self._connect() as db:
            rows = db.execute("SELECT * FROM l1_experience_versions WHERE status='approved' "
                              "ORDER BY lesson,version").fetchall()
        available = {}
        excluded = {}
        material = material_key(scope["material"])
        for row in rows:
            identifier = f"{row['lesson']}@{row['version']}"
            card = json.loads(row["card"])
            sources = [EvidenceRef.from_dict(s) for s in card["sources"]]
            reason = None
            if any(card[k] != scope[k] for k in ("domain", "absorber", "edge")) or material not in card["material_keys"]:
                reason = "material_or_edge_mismatch"
            elif card["policy"] != policy:
                reason = "stale_gate_policy"
            elif any(same_spectrum(r.spectrum, current_spectrum) for r in sources):
                reason = "same_spectrum"
            elif any(not f.current() for r in sources for f in r.files()):
                reason = "stale_source"
            if reason:
                excluded[identifier] = reason
            else:
                available[identifier] = dict(card, id=identifier, review=json.loads(row["review"]))
        revision = hashlib.sha256(json_text(available).encode()).hexdigest()
        return revision, available, excluded
