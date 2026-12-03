"""Memory package of the XAFS agent engine.

Two stores, both plain local tables (SQLite single-file, zero external deps):

- ``experience_entries``: cross-sample lessons ("when trigger happened, try
  suggestion"), written by the post-analysis reviewer and read (injected) by
  the L2 interpretation expert.
- ``sample_profiles``: per-sample facts (material family, instrument format,
  last verdict) that save re-discovery on repeated analyses.

Plain-language mental model (see blueprint §9.3): a notebook of sticky notes.
Recall = flip to the notes matching domain + material family + this run's
difficulty; injection only happens when a note matches (empty recall renders
to an empty block, so the L2 prompt stays byte-identical to the no-memory
case).
"""

from __future__ import annotations

import logging
import os
import re
import sqlite3
import time
from dataclasses import dataclass, field
from pathlib import Path
from typing import Dict, Iterable, List, Optional

logger = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS experience_entries (
    id INTEGER PRIMARY KEY,
    created_at TEXT NOT NULL,
    domain TEXT NOT NULL DEFAULT '',
    material_family TEXT NOT NULL DEFAULT '',
    stage TEXT NOT NULL DEFAULT 'fit',
    trigger TEXT NOT NULL,
    suggestion TEXT NOT NULL,
    summary TEXT NOT NULL,
    source_sample TEXT NOT NULL DEFAULT '',
    outcome TEXT NOT NULL DEFAULT 'unverified',
    status TEXT NOT NULL DEFAULT 'active'
);
CREATE TABLE IF NOT EXISTS sample_profiles (
    sample_id TEXT PRIMARY KEY,
    domain TEXT NOT NULL DEFAULT '',
    material_family TEXT NOT NULL DEFAULT '',
    instrument_format TEXT NOT NULL DEFAULT '',
    absorber TEXT NOT NULL DEFAULT '',
    edge TEXT NOT NULL DEFAULT '',
    last_verdict TEXT NOT NULL DEFAULT '',
    updated_at TEXT NOT NULL
);
"""

# Words that carry no retrieval signal in trigger/summary matching.
_STOP = {"the", "a", "an", "is", "was", "of", "to", "in", "for", "and",
         "or", "with", "from", "that", "this", "it", "not", "no", "on",
         "be", "by", "at", "as", "are", "were", "has", "have", "had",
         "fit", "fits", "fitting", "gate", "result", "results", "report"}


def _tokens(text: str) -> set:
    return {t for t in re.findall(r"[a-zA-Z][a-zA-Z0-9_]{2,}", (text or "").lower())
            if t not in _STOP}


@dataclass
class ExperienceEntry:
    """One sticky note in the experience table.

    ``stage`` routes the note to its consumer layer: 'fit' lessons are read by
    the L1 fitting loop (preload + recall_experience tool), 'interpret'
    lessons by the L2 expert. A layer only ever sees its own stage — fitting
    lessons are useless to an expert whose fit already completed.
    """

    domain: str
    trigger: str
    suggestion: str
    material_family: str = ""
    stage: str = "fit"                  # fit | interpret
    source_sample: str = ""
    outcome: str = "unverified"     # validated / unverified
    summary: str = ""
    created_at: str = field(default_factory=lambda: time.strftime(
        "%Y-%m-%dT%H:%M:%S"))
    review_status: str = 'pending'
    source_run: str = ''

    def normalized_key(self) -> str:
        """Identity of a lesson for de-duplication (trigger+suggestion)."""
        return (self.trigger.strip().lower()
                + "||" + self.suggestion.strip().lower())


class ExperienceStore:
    """Local experience notebook (SQLite single file under ``memory_dir``)."""

    def __init__(self, memory_dir: str):
        self.dir = Path(memory_dir).expanduser()
        self.dir.mkdir(parents=True, exist_ok=True)
        self._path = self.dir / "memory.db"
        with sqlite3.connect(str(self._path)) as conn:
            conn.executescript(_SCHEMA)
            columns = {r[1] for r in conn.execute('PRAGMA table_info(experience_entries)')}
            if 'review_status' not in columns:
                conn.execute("ALTER TABLE experience_entries ADD COLUMN review_status TEXT NOT NULL DEFAULT 'pending'")
                # Historical 'validated' is a fitting outcome, not a human approval.
            if 'source_run' not in columns:
                conn.execute("ALTER TABLE experience_entries ADD COLUMN source_run TEXT NOT NULL DEFAULT ''")
            conn.execute('CREATE TABLE IF NOT EXISTS experience_reviews(id INTEGER PRIMARY KEY, entry_id INTEGER, at REAL, decision TEXT, reviewer TEXT, reason TEXT)')

    # ------------------------------------------------------------------
    # Write path
    # ------------------------------------------------------------------

    def add_experience(self, entry: ExperienceEntry) -> bool:
        """Insert a lesson; returns False when it is a duplicate.

        A new lesson with the same (stage, trigger) as an existing ACTIVE
        lesson but a different suggestion supersedes the old one (the old row
        is marked ``superseded``) — the newest advice for the same situation
        wins.
        """
        summary = entry.summary or f"{entry.trigger} -> {entry.suggestion}"
        if entry.review_status not in {'pending','approved'}:
            raise ValueError('New experiences must be pending or explicitly approved')
        with sqlite3.connect(str(self._path)) as conn:
            conn.execute('BEGIN IMMEDIATE')
            rows = conn.execute(
                "SELECT id, suggestion FROM experience_entries "
                "WHERE stage = ? AND trigger = ? AND status = 'active' AND domain=? AND material_family=? AND review_status=?",
                (entry.stage, entry.trigger.strip(), entry.domain, entry.material_family, entry.review_status),
            ).fetchall()
            for row_id, old_suggestion in rows:
                if old_suggestion == entry.suggestion.strip():
                    return False  # exact duplicate — keep the original
                conn.execute(
                    "UPDATE experience_entries SET status = 'superseded' "
                    "WHERE id = ?", (row_id,),
                )
            conn.execute(
                "INSERT INTO experience_entries "
                "(created_at, domain, material_family, stage, trigger, "
                " suggestion, summary, source_sample, outcome, status, review_status, source_run) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, 'active', ?, ?)",
                (entry.created_at, entry.domain, entry.material_family,
                 entry.stage, entry.trigger.strip(), entry.suggestion.strip(),
                 summary, entry.source_sample, entry.outcome, entry.review_status, entry.source_run),
            )
        return True

    def review(self, entry_id, decision, *, reviewer, reason):
        if decision not in {'approved','withdrawn'} or not reviewer.strip() or not reason.strip():
            raise ValueError('Explicit decision, reviewer and reason are required')
        with sqlite3.connect(str(self._path), timeout=30) as conn:
            conn.execute('BEGIN IMMEDIATE')
            row = conn.execute('SELECT domain,material_family,stage,trigger FROM experience_entries WHERE id=?',(entry_id,)).fetchone()
            if row is None: raise KeyError(entry_id)
            if decision == 'approved':
                conn.execute("UPDATE experience_entries SET status='superseded' WHERE domain=? AND material_family=? AND stage=? AND trigger=? AND id!=? AND review_status='approved'", (*row,entry_id))
            conn.execute("UPDATE experience_entries SET review_status=?,status=? WHERE id=?",
                         (decision,'active' if decision=='approved' else 'withdrawn',entry_id))
            conn.execute('INSERT INTO experience_reviews(entry_id,at,decision,reviewer,reason) VALUES(?,?,?,?,?)',
                         (entry_id,time.time(),decision,reviewer,reason))

    def list_entries(self):
        with sqlite3.connect(str(self._path)) as conn:
            conn.row_factory = sqlite3.Row
            return [dict(r) for r in conn.execute('SELECT * FROM experience_entries ORDER BY id')]

    def update_sample_profile(self, profile: Dict[str, str]) -> None:
        """Upsert one sample profile row."""
        with sqlite3.connect(str(self._path)) as conn:
            conn.execute(
                "INSERT INTO sample_profiles "
                "(sample_id, domain, material_family, instrument_format, "
                " absorber, edge, last_verdict, updated_at) "
                "VALUES (?, ?, ?, ?, ?, ?, ?, ?) "
                "ON CONFLICT(sample_id) DO UPDATE SET "
                " domain=excluded.domain, material_family=excluded.material_family, "
                " instrument_format=excluded.instrument_format, "
                " absorber=excluded.absorber, edge=excluded.edge, "
                " last_verdict=excluded.last_verdict, "
                " updated_at=excluded.updated_at",
                (profile["sample_id"], profile.get("domain", ""),
                 profile.get("material_family", ""),
                 profile.get("instrument_format", ""),
                 profile.get("absorber", ""), profile.get("edge", ""),
                 profile.get("last_verdict", ""),
                 time.strftime("%Y-%m-%dT%H:%M:%S")),
            )

    def get_sample_profile(self, sample_id: str) -> Optional[Dict[str, str]]:
        from ..operations.runtime import CURRENT_RUN
        from ..operations.common import fingerprint
        session = CURRENT_RUN.get()
        key = 'profile:' + fingerprint(sample_id)
        cached = session.get(key) if session else None
        if cached is not None: return cached['profile']
        with sqlite3.connect(str(self._path)) as conn:
            row = conn.execute(
                "SELECT * FROM sample_profiles WHERE sample_id = ?",
                (sample_id,),
            ).fetchone()
        if row is None:
            if session: session.put(key,'profile',{'profile':None})
            return None
        keys = ["sample_id", "domain", "material_family", "instrument_format",
                "absorber", "edge", "last_verdict", "updated_at"]
        profile = dict(zip(keys, row))
        if session: session.put(key,'profile',{'profile':profile})
        return profile

    # ------------------------------------------------------------------
    # Read path
    # ------------------------------------------------------------------

    def recall(self, domain: str = "", material_family: str = "",
               query_text: str = "", top_k: int = 3,
               stage: str = "") -> List[Dict[str, str]]:
        """Find the most relevant active lessons for the current situation.

        Two-stage: (1) the table filters by domain/status/stage (and material
        family when one is known), returning recent candidates; (2)
        token-overlap ranking against ``query_text`` picks the winners.
        Semantic ranking (embedding) plugs in here later without changing the
        callers — the hybrid upgrade path from the blueprint.

        No-hit semantics: when a query is given but nothing matches, returns
        [] — an unmatched recall must NEVER fall back to unrelated entries
        (that would turn memory into noise).
        """
        from ..operations.runtime import CURRENT_RUN
        from ..operations.common import fingerprint
        session = CURRENT_RUN.get()
        key = 'memory:' + fingerprint([domain,material_family,query_text,top_k,stage])
        cached = session.get(key) if session else None
        if cached is not None: return cached['entries']
        sql = ("SELECT * FROM experience_entries WHERE status = 'active' AND review_status = 'approved'")
        params: list = []
        if domain:
            sql += " AND domain = ?"
            params.append(domain)
        if stage:
            sql += " AND stage = ?"
            params.append(stage)
        if material_family:
            sql += " AND (material_family = ? OR material_family = '')"
            params.append(material_family)
        sql += " ORDER BY id DESC LIMIT 50"
        with sqlite3.connect(str(self._path)) as conn:
            rows = conn.execute(sql, params).fetchall()
        if not rows:
            if session: session.put(key,'memory',{'entries':[]})
            return []
        keys = ["id", "created_at", "domain", "material_family", "stage",
                "trigger", "suggestion", "summary", "source_sample",
                "outcome", "status", "review_status", "source_run"]
        entries = [dict(zip(keys, r)) for r in rows]

        query_tokens = _tokens(query_text)
        if query_tokens:
            def _score(e: Dict[str, str]) -> int:
                hay = _tokens(e["trigger"]) | _tokens(e["summary"])
                return len(hay & query_tokens)

            scored = sorted(entries, key=_score, reverse=True)
            matched = [e for e in scored if _score(e) > 0]
            entries = (matched or [])[:top_k]
        else:
            entries = entries[:top_k]
        if session: session.put(key,'memory',{'entries':entries})
        return entries


    def recall_block(self, domain: str = "", material_family: str = "",
                     query_text: str = "", top_k: int = 3,
                     stage: str = "") -> str:
        """Convenience: recall + render in one call (empty string on no hit).

        Satisfies the L2 node's ExperienceProvider protocol so the engine can
        wire the store in without the node knowing about storage.
        """
        return render_experience_block(
            self.recall(domain, material_family, query_text, top_k,
                        stage=stage)
        )


def render_experience_block(entries: Iterable[Dict[str, str]]) -> str:
    """Render recalled lessons into the fixed [EXPERIENCE] prompt block.

    Pure function: empty input -> empty string (no injection at all), which
    tests lock so a no-hit recall leaves the L2 prompt byte-identical to the
    no-memory case.
    """
    items = list(entries)
    if not items:
        return ""
    lines = ["[EXPERIENCE] — recalled lessons from past analyses. Use them as "
             "references only, never as facts about the current sample:"]
    for e in items:
        src = e.get("source_sample") or "?"
        when = (e.get("created_at") or "?")[:10]
        status = e.get("outcome") or "unverified"
        lines.append(f"- trigger: {e.get('trigger')} -> {e.get('suggestion')} "
                     f"(source: {src} @ {when}, {status})")
    return "\n".join(lines)
