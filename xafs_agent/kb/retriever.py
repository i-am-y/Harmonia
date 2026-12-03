"""Knowledge retriever — hybrid (vector + keyword) retrieval over the KB.

Two backends (blueprint §10.5):
- vector: ChromaDB collection holding precomputed embeddings (the collection
  is created WITHOUT an embedding function — vectors come from the pluggable
  :class:`Embedder`, which keeps Chroma decoupled from sentence-transformers);
- keyword: Okapi BM25 (:mod:`.bm25`), the industry-standard lexical ranking.

Retrieval fuses both by reciprocal-rank fusion (RRF). When no embedding
model is available/cached the retriever degrades to the keyword backend —
that is also the no-GPU runtime path and the offline test path.

Index sync is incremental and idempotent: chunk ids carry a content hash
(``{source}#chunk{i}@{hash12}``), so a changed chunk produces a new id and
startup diffing adds/deletes exactly the difference (migrated from
SynchroAgent).

The collection name fingerprints BOTH the embedding model (vector spaces
must never mix) and the resolved KB path (two KBs on one machine must not
share a collection).
"""

from __future__ import annotations

import hashlib
import logging
import math
import threading
from functools import wraps
from contextlib import contextmanager
from pathlib import Path
from typing import Dict, Iterable, List, Optional

from .bm25 import BM25Index
from .chunker import (PARENT_MAX_CHARS, chunk_document,
                      extract_parent_blocks)
from .cleaner import clean_document
from .embedder import BgeM3Embedder, Embedder, collection_name, model_is_cached
from .ingestion import load_documents
from .relevance import compatible_material, lexical_evidence

logger = logging.getLogger(__name__)

_RRF_K = 60
_QUERY_MULT = 3              # per-backend candidates before fusion
_BATCH = 32
_MIN_DOC_CHARS = 50

def synchronized(function):
    @wraps(function)
    def call(self, *args, **kwargs):
        with self._lock:
            return function(self, *args, **kwargs)
    return call

# Small-to-big injection budget: ranked parent blocks are accumulated up to
# this many chars (~4000 tokens at this corpus's ~2.4 chars/token, measured
# with the bge-m3 tokenizer). Mirrors chunker.PARENT_MAX_CHARS by design:
# any parent block that exists fits the whole budget when it is the only
# hit, and oversized parents are paragraph-truncated into the remainder.
_BUDGET_CHARS = PARENT_MAX_CHARS
_MIN_PARENT_FRAGMENT = 400   # don't inject a truncated stub below this

# Blueprint §10.1: reference cards + methods are the PRIMARY comparison
# layer, literature is supporting evidence. bge-m3 dense similarity is
# poorly discriminative across long same-domain chunks (cosines bunch in a
# ~0.05 band), so curated-layer hits get a fusion boost — the keyword leg
# often orders them well because cards use the query's own vocabulary. If
# only keyword results survive, apply the boost to BM25 scores rather than
# reciprocal ranks so strongly relevant literature can still lead.
_SECTION_WEIGHT = {"reference_cards": 1.5, "methods": 1.5, "literature": 1.0}


# ---------------------------------------------------------------------------
# Rendering (single template source — tests lock it)
# ---------------------------------------------------------------------------

def _truncate_paragraph(text: str, limit: int) -> str:
    """Cut at a paragraph boundary within ``limit`` chars."""
    if len(text) <= limit:
        return text
    cut = text.rfind("\n\n", 0, limit)
    if cut >= limit // 2:
        return text[:cut].rstrip()
    return text[:limit].rstrip() + " …"


def _highlight_hits(text: str, anchors: Iterable[str]) -> str:
    """Mark the lines that child hits point at inside a parent block.

    Each anchor locates a retrieved child's own body line; the line gets a
    ``[HIT] `` prefix. Anchors that no longer occur verbatim in the parent
    (assembly edge cases) are skipped — highlighting is best-effort and
    must never corrupt the text.
    """
    for anchor in anchors:
        anchor = (anchor or "").strip()
        if not anchor:
            continue
        pos = text.find(anchor)
        if pos < 0:
            continue
        line_start = text.rfind("\n", 0, pos) + 1
        if text[line_start:line_start + 6] == "[HIT] ":
            continue  # already marked (adjacent child hits, same line)
        text = text[:line_start] + "[HIT] " + text[line_start:]
    return text


def render_evidence_block(items: Iterable[Dict]) -> str:
    """Render parent blocks into the fixed [LITERATURE EVIDENCE] block.

    Each item: ``{source, content, hits=[anchor, ...]}`` — the parent block
    text with its hit lines highlighted. Pure function: no items -> empty
    string (no injection), so a no-hit retrieval leaves the L2 prompt
    byte-identical to the no-KB case.
    """
    blocks = []
    for c in items:
        src = c.get("source") or "?"
        text = (c.get("content") or "").strip()
        text = _highlight_hits(text, c.get("hits") or [])
        blocks.append(f"[Source: {src}] {text}")
    if not blocks:
        return ""
    lines = [
        "[LITERATURE EVIDENCE] — retrieved domain literature for comparison. "
        "These are UNVERIFIED literature claims: quote them only with their "
        "[Source], and never present them as facts about the current sample. "
        "Lines marked [HIT] are the retrieved fragments; the surrounding "
        "text is their parent section for context.",
    ]
    lines.extend(blocks)
    return "\n\n".join(lines)


# ---------------------------------------------------------------------------
# Retriever
# ---------------------------------------------------------------------------

class KnowledgeRetriever:
    """Hybrid knowledge retriever over one KB directory."""

    def __init__(
        self,
        kb_path: str,
        index_dir: Optional[str] = None,
        embedder_name: str = "BAAI/bge-m3",
        embedder: Optional[Embedder] = None,
        vector_min_similarity: Optional[float] = None,
    ):
        self.kb_path = Path(kb_path).expanduser().resolve()
        self._lock = threading.RLock()
        self._pins = 0
        if not self.kb_path.is_dir():
            raise FileNotFoundError(f"Knowledge base directory not found: {self.kb_path}")
        self.index_dir = Path(index_dir or "~/.xafs_agent/kb_index").expanduser()
        self.embedder_name = embedder_name
        # Injected embedder (tests) wins; otherwise bge-m3 only when cached
        # locally — an uncached model degrades to keyword, never downloads.
        self._embedder = embedder
        if self._embedder is None and model_is_cached(embedder_name):
            self._embedder = BgeM3Embedder(embedder_name)
        model_name = self._embedder.name if self._embedder else embedder_name
        # Corpus calibration: BGE-M3 cosine floor, not a universal confidence.
        self.vector_min_similarity = (0.50 if model_name.lower() == 'baai/bge-m3'
                                      else None) if vector_min_similarity is None else vector_min_similarity
        if self.vector_min_similarity is not None and not (-1 <= self.vector_min_similarity <= 1):
            raise ValueError('vector_min_similarity must be finite and between -1 and 1')
        self.ingestion_report = []
        self.index_error = None
        self.query_error = None

        self._chunks: List[Dict] = []          # child chunks (embedded/retrieved)
        self._parents: Dict[str, Dict] = {}     # parent_id -> parent block
        self._bm25: Optional[BM25Index] = None  # keyword leg statistics
        self._chunks_ready = False
        self._client = None
        self._collection = None
        self._chroma_ready = False
        self._chroma_tried = False

    # ------------------------------------------------------------------
    # Init / index
    # ------------------------------------------------------------------

    @synchronized
    def preflight(self):
        snapshot = self.snapshot()
        if not self._chunks:
            raise ValueError('Knowledge base contains no reviewed searchable chunks')
        failures = sum(r.get('state') == 'failed' for r in self.ingestion_report)
        return dict(state='degraded' if failures else 'ready', reason='document_review_failures' if failures else None,
            kb_path=str(self.kb_path), index_path=str(self.index_dir.resolve()),
            knowledge_revision=snapshot['revision'], searchable_chunks=len(self._chunks),
            searchable_files=sum(r.get('state') == 'ready' for r in self.ingestion_report),
            ingestion_failures=failures, embedding_model=self.embedder_name,
            vector_available=self._embedder is not None, index_initialized=self._chroma_ready)

    def _load_chunks(self) -> None:
        chunks: List[Dict] = []
        parents: Dict[str, Dict] = {}
        documents, self.ingestion_report = load_documents(self.kb_path)
        for document in documents:
            rel = document['source']
            cleaned = clean_document(document['content'])
            if len(cleaned.strip()) < _MIN_DOC_CHARS:
                document['receipt'].update(state='failed', reason='No usable text after cleaning')
                continue
            try:
                doc_chunks = chunk_document(cleaned, rel)
            except ValueError as exc:
                document['receipt'].update(state='failed', reason=str(exc))
                continue
            for p in extract_parent_blocks(cleaned, rel):
                parents[p["parent_id"]] = p
            document['receipt']['chunks'] = len(doc_chunks)
            for i, c in enumerate(doc_chunks):
                c["id"] = f"{rel}#chunk{i}@{hashlib.md5(c['content'].encode('utf-8')).hexdigest()[:12]}"
                chunks.append(c)
        self._chunks = chunks
        self._parents = parents
        self._bm25 = BM25Index(chunks)
        self._chunks_ready = True
        logger.info("KB keyword docs ready: %d chunks / %d parents from %s",
                    len(chunks), len(parents), self.kb_path)

    @synchronized
    def snapshot(self):
        """Exact searchable text and parser/chunker identity used by this instance."""
        from ..operations.common import fingerprint, digest
        if not self._chunks_ready: self._load_chunks()
        algorithms = {name:digest(Path(__file__).with_name(name)) for name in
                      ('chunker.py','cleaner.py','ingestion.py','relevance.py','retriever.py')}
        payload = dict(chunks=self._chunks, parents=self._parents, receipts=self.ingestion_report,
                       embedder=self.embedder_name, algorithms=algorithms,
                       vector_min_similarity=self.vector_min_similarity)
        return dict(payload, revision=fingerprint(payload))

    @contextmanager
    def pin(self):
        with self._lock: self._pins += 1
        try: yield self
        finally:
            with self._lock: self._pins -= 1

    @synchronized
    def _ensure_ready(self) -> None:
        if not self._chunks_ready:
            self._load_chunks()
        if any(r['state'] == 'failed' for r in self.ingestion_report):
            raise ValueError('KB ingestion incomplete; inspect per-file ingestion_report')
        if self._chroma_ready or self._chroma_tried:
            return
        self._chroma_tried = True
        if self._embedder is None:
            logger.info("KB: no embedding model available — keyword backend")
            return
        try:
            self._init_chroma()
            self._chroma_ready = True
        except Exception as exc:
            self.index_error = f'{type(exc).__name__}: {exc}'
            logger.warning("KB: Chroma init failed — keyword backend only: %s", exc)

    def _init_chroma(self) -> None:
        import chromadb
        from chromadb.config import Settings as ChromaSettings

        self.index_dir.mkdir(parents=True, exist_ok=True)
        client = chromadb.PersistentClient(
            path=str(self.index_dir),
            settings=ChromaSettings(anonymized_telemetry=False),
        )
        name = collection_name(self.kb_path, self._embedder.name) + '-' + self.snapshot()['revision'][:16]
        self._client = client
        previous = self._collection
        previous_name = getattr(self, '_collection_name', None)
        self._collection = client.get_or_create_collection(
            name=name, metadata={"hnsw:space": "cosine"})
        self._collection_name = name
        from ..operations.common import atomic_json, file_lock
        try:
            with file_lock(self.index_dir / (name + '.lock'), blocking=True):
                self._index_chromadb()
                atomic_json(self.index_dir / (name + '.snapshot.json'), self.snapshot())
        except Exception:
            self._collection, self._collection_name = previous, previous_name
            raise

    def _index_chromadb(self, force=False) -> None:
        """Incremental sync: embed/add new chunks, delete stale (hash ids)."""
        desired = {c["id"]: c for c in self._chunks}
        existing = set(self._collection.get(include=["metadatas"]).get("ids", []))

        stale = existing - set(desired)
        new_ids = set(desired) if force else set(desired) - existing
        if new_ids:
            batch: List[Dict] = []
            for cid in desired:
                if cid in new_ids:
                    batch.append(desired[cid])
                    if len(batch) >= _BATCH:
                        self._embed_batch(batch)
                        batch = []
            if batch:
                self._embed_batch(batch)
        # Add/replace all new vectors successfully before removing old ones.
        stale = sorted(stale)
        for start in range(0, len(stale), 200):
            self._collection.delete(ids=stale[start:start + 200])
        if set(self._collection.get()['ids']) != set(desired):
            raise RuntimeError('Vector ID coverage differs from current chunks')
        self.index_error = None
        if stale or new_ids:
            logger.info("KB index synced: +%d -%d chunks (%d total)",
                        len(new_ids), len(stale), len(desired))
        else:
            logger.info("KB index up to date (%d chunks)", len(desired))

    def _embed_batch(self, chunks: List[Dict]) -> None:
        vectors = self._embedder.embed_texts([c["content"] for c in chunks])
        self._collection.upsert(
            ids=[c["id"] for c in chunks],
            embeddings=vectors,
            documents=[c["content"] for c in chunks],
            metadatas=[{
                "source": c["source"],
                "top_dir": c["top_dir"],
                "kb_section": c["kb_section"],
                "title": c["title"],
            } for c in chunks],
        )

    @synchronized
    def reindex(self, force: bool = False) -> dict:
        """Reload docs from disk, sync (force: recompute vectors) and report status.

        Docs are RELOADED first — the in-memory keyword list and the desired
        index state must reflect files added/changed/deleted since startup,
        otherwise a host dropping a new paper into the KB would never be
        picked up.
        """
        if self._pins:
            raise RuntimeError('Cannot rebuild a retriever used by an active durable run')
        self._load_chunks()
        self._chroma_tried = False  # an explicit sync may retry a transient failure
        self._chroma_ready = False
        self._ensure_ready()
        if self._chroma_ready and self._collection is not None:
            try:
                from ..operations.common import file_lock
                with file_lock(self.index_dir / (self._collection_name + '.lock'), blocking=True):
                    self._index_chromadb(force=force)
            except Exception as exc:
                self._chroma_ready = False
                self.index_error = f'{type(exc).__name__}: {exc}'
        return self.status(initialize=False)

    # ------------------------------------------------------------------
    # Retrieval
    # ------------------------------------------------------------------

    def _keyword_candidates(self, query: str, n: int, domain: Optional[str],
                            *, boost_sections: bool = False):
        """Okapi BM25 top-n within the domain (no shared token -> 0 -> out)."""
        scored = self._bm25.score(query)
        if boost_sections:
            # Preserve relevance-score differences in keyword-only mode.
            # Multiplying reciprocal ranks instead discards those gaps.
            scored.sort(key=lambda item: item[0] * _SECTION_WEIGHT.get(
                item[1].get('kb_section', ''), 1.0), reverse=True)
        out = []
        for _score, chunk in scored:
            if domain and chunk.get("top_dir") != domain:
                continue
            if not lexical_evidence(query, chunk['content'], methods=chunk.get('kb_section') == 'methods'):
                continue
            out.append(chunk)
            if len(out) >= n:
                break
        return out

    def _vector_candidates(self, query: str, n: int, domain: Optional[str]):
        if not (self._chroma_ready and self._collection is not None):
            return []
        coll = self._collection
        total = coll.count()
        if total == 0:
            return []
        k = min(n, total)
        where = {"top_dir": domain} if domain else None
        try:
            vec = self._embedder.embed_texts([query])[0]
            res = coll.query(query_embeddings=[vec], n_results=k, where=where)
        except Exception as exc:
            logger.warning("KB vector query failed: %s", exc)
            self.query_error = type(exc).__name__
            return []
        ids = (res.get('ids') or [[]])[0]
        distances = (res.get('distances') or [[]])[0]
        # Map chroma hits back onto the real in-memory chunks so candidate
        # IDs match the keyword path — RRF fusion then de-duplicates instead
        # of returning the same chunk twice.
        by_id = {c['id']: c for c in self._chunks}
        out = []
        for cid, distance in zip(ids, distances):
            if not isinstance(distance, (int, float)) or not math.isfinite(distance):
                continue
            similarity = 1.0 - distance
            match = by_id.get(cid)
            if match is None or not compatible_material(query, match['content'], methods=match.get('kb_section') == 'methods'):
                continue
            if self.vector_min_similarity is not None:
                if similarity < self.vector_min_similarity:
                    continue
            elif not lexical_evidence(query, match['content'], methods=match.get('kb_section') == 'methods'):
                continue  # a different model needs its own calibrated threshold
            out.append(match)
        return out

    @synchronized
    def retrieve_chunks(self, query: str, n_results: int = 4,
                        domain: Optional[str] = None) -> List[Dict]:
        """Hybrid retrieval: RRF fusion of vector + keyword candidates."""
        query = (query or "").strip()
        self.query_error = None
        if not query or n_results <= 0:
            return []
        self._ensure_ready()
        if not self._chunks:
            return []

        lists = []
        vec = self._vector_candidates(query, n_results * _QUERY_MULT, domain)
        if vec:
            lists.append(vec)
        kw = self._keyword_candidates(query, n_results * _QUERY_MULT, domain,
                                      boost_sections=not vec)
        if kw:
            lists.append(kw)
        if not lists:
            return []
        if len(lists) == 1:
            # No fusion is needed for one surviving backend. Section weights
            # on near-equal reciprocal ranks would promote weak card matches
            # over the backend's strongest topic-specific literature hits.
            return lists[0][:n_results]

        # Reciprocal-rank fusion over candidate ids (curated KB layers get
        # a section weight — see _SECTION_WEIGHT).
        rrf: Dict[str, float] = {}
        for ranked in lists:
            for rank, c in enumerate(ranked):
                cid = c["id"]
                w = _SECTION_WEIGHT.get(c.get("kb_section", ""), 1.0)
                rrf[cid] = rrf.get(cid, 0.0) + w / (_RRF_K + rank + 1)
        fused = sorted(rrf.items(), key=lambda x: x[1], reverse=True)[:n_results]
        by_id = {c["id"]: c for lst in lists for c in lst}
        return [by_id[cid] for cid, _ in fused]

    def _children_to_parents(self, children: List[Dict]):
        """Ranked child hits -> ordered unique parent blocks + their anchors.

        Small-to-big: children decide WHAT was hit and in which order;
        parents provide the CONTEXT injected into the prompt. Multiple
        children of one parent collapse into one block carrying all their
        anchors for highlighting.
        """
        order: List[str] = []
        anchors: Dict[str, List[str]] = {}
        hit_chunks: Dict[str, List[str]] = {}
        for c in children:
            pid = c.get("parent_id")
            if not pid or pid not in self._parents:
                continue
            if pid not in anchors:
                order.append(pid)
                anchors[pid] = []
                hit_chunks[pid] = []
            if c['content'] not in hit_chunks[pid]:
                hit_chunks[pid].append(c['content'])
            if c.get("anchor") and c["anchor"] not in anchors[pid]:
                anchors[pid].append(c["anchor"])
        return [dict(self._parents[pid], hits=anchors[pid], hit_chunks=hit_chunks[pid]) for pid in order]

    @synchronized
    def retrieve_block(self, query_text: str = "",
                       domain: Optional[str] = None,
                       top_k: int = 4) -> str:
        """Small-to-big retrieval + render ('' on no hit).

        Child chunks are retrieved and ranked as before (hybrid fusion),
        then mapped to parent blocks. Oversized context falls back to complete
        ranked child chunks within the budget; hit lines are highlighted.
        Signature satisfies the L2 node's KnowledgeProvider protocol.
        """
        query_text = (query_text or "").strip()
        if not query_text or top_k <= 0:
            return ""
        children = self.retrieve_chunks(query_text, n_results=top_k * 3,
                                        domain=domain)
        if not children:
            return ""
        parents = self._children_to_parents(children)

        selected: List[Dict] = []
        total = 0
        for p in parents:
            if len(selected) >= top_k:
                break
            content = p["content"]
            if total + len(content) <= _BUDGET_CHARS:
                selected.append(p)
                total += len(content)
                continue
            # Never replace a tail hit with the beginning of its parent.
            # If full context does not fit, keep complete ranked child chunks.
            remaining = _BUDGET_CHARS - total
            excerpt = '[CONTEXT TRIMMED — complete retrieved chunks follow]\n\n'
            included = []
            for child_text in p['hit_chunks']:
                if len(excerpt) + len(child_text) + 2 > remaining:
                    continue
                excerpt += child_text + '\n\n'
                included.append(child_text)
            if included:
                selected.append(dict(p, content=excerpt.rstrip(),
                                     hits=[a for a in p['hits'] if a in excerpt]))
                total += len(excerpt)
        return render_evidence_block(selected)

    # ------------------------------------------------------------------
    # Introspection
    # ------------------------------------------------------------------

    def status(self, initialize=True) -> dict:
        if initialize:
            self._ensure_ready()
        elif not self._chunks_ready:
            self._load_chunks()
        return {
            "backend": ("chroma" if self._chroma_ready else
                        ("keyword" if self._chunks_ready else "none")),
            "embedder": self._embedder.name if self._embedder else None,
            "collection": getattr(self, "_collection_name", None),
            "chunks": len(self._chunks),
            "files": len({c["source"] for c in self._chunks}),
            "kb_path": str(self.kb_path),
            "vector_count": self._collection.count() if self._collection is not None else None,
            "vector_min_similarity": self.vector_min_similarity,
            "index_checked": self._chroma_ready,
            "index_error": self.index_error,
            "ingestion_report": self.ingestion_report,
        }
