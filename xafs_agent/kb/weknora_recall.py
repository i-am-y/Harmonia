"""Shared WeKnora recall for Harmonia's initial and targeted evidence searches."""
from __future__ import annotations

from collections import defaultdict
from concurrent.futures import ThreadPoolExecutor
from contextlib import contextmanager
from contextvars import ContextVar
from functools import lru_cache
import re
import time

from requests import ConnectTimeout, ReadTimeout

from ..operations.common import fingerprint
from .relevance import _formula_symbols
from .structured import inside, read, sha
from .weknora_bridge import WeKnoraResponseError
from .weknora_store import ACTIVE, KB_ROOT, SETTINGS, WeKnora, digest_text, import_path, mapping_path


@lru_cache(maxsize=1000)
def version(key):
    item = read(import_path(key))
    index = read(mapping_path(item["knowledge_id"]))
    if (item["key"], item["kb_id"], item["knowledge_id"]) != (
            key, index["kb_id"], index["knowledge_id"]) or index["key"] != key:
        raise ValueError("WeKnora map and published Harmonia evidence identify different versions")
    if index["missing_canonical_ids"] or index["uncovered_claims"]:
        raise ValueError("Incomplete approved WeKnora chunk mapping")
    return item, index["chunks"]


def graph_terms(intent):
    text = " ".join((intent.bm25_query, intent.vector_query))
    text = text.translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉–−", "0123456789--"))
    edges = [f"{element} {edge.upper()}-edge" for element, edge in re.findall(
        r"(?<![A-Za-z])([A-Z][a-z]?)\s+(K|L[123]?|M[12345]?)\s*[- ]?\s*(?:[Ee]dge|边)", text)]
    formulas = [token for token in re.findall(r"[A-Za-z][A-Za-z0-9]*", text)
                if len(_formula_symbols(token)) > 1 and (any(char.islower() for char in token) or
                   any(char.isdigit() for char in token))]
    methods = []
    if re.search(r"\bRMC\b|reverse monte carlo|反向蒙特卡洛", text, re.I):
        methods.append("RMC")
    for method in ("EXAFS", "XANES", "HERFD", "wavelet transform", "Fourier transform"):
        if re.search(r"(?<![A-Za-z])" + re.escape(method) + r"(?![A-Za-z])", text, re.I):
            methods.append(method)
    # Give material, edge and specific method distinct search slots.
    return list(dict.fromkeys([*formulas[:1], *edges[:1], *methods[:1], *formulas[1:]]))[:3]


class WeKnoraRecall:
    workbench_validation_mode = "sealed_weknora_versions"
    provider = "weknora"

    def __init__(self, *, graph=True, sources=None, version_keys=None, client_factory=WeKnora):
        self.include_graph = graph
        self.sources = frozenset(sources) if sources is not None else None
        self.requested_versions = frozenset(version_keys) if version_keys is not None else None
        self._client_factory = client_factory
        self._view = ContextVar(f"atlas-weknora-view-{id(self)}", default=None)

    def for_versions(self, keys):
        return WeKnoraRecall(graph=self.include_graph, sources=self.sources, version_keys=keys,
                             client_factory=self._client_factory)

    @contextmanager
    def pin(self):
        if self._view.get() is not None:
            yield self
            return
        active = read(ACTIVE)
        kb_id = read(SETTINGS)["kb_id"]
        if kb_id != active["kb_id"]:
            raise ValueError("Active evidence registry is bound to another WeKnora library")
        if self.requested_versions is not None and not self.requested_versions <= set(active["versions"].values()):
            raise ValueError("An evidence version was superseded during this report")
        entries, chunks, receipts = {}, [], []
        for identity, key in sorted(active["versions"].items()):
            if self.requested_versions is not None and key not in self.requested_versions:
                continue
            item, mapping = version(key)
            if (item["identity"], item["kb_id"]) != (identity, kb_id):
                raise ValueError("Unexpected active WeKnora evidence version")
            if self.sources is not None and item["source"] not in self.sources:
                continue
            entries[item["knowledge_id"]] = (item, mapping)
            chunks.extend(dict(chunk, weknora_version_key=key, weknora_knowledge_id=item["knowledge_id"])
                          for chunk in item["canonical"])
            receipts.append(item["receipt"])
        if not entries:
            raise ValueError("WeKnora has no active, sealed Harmonia evidence in the requested scope")
        keys = sorted(item["key"] for item, _ in entries.values())
        snapshot = {"provider": self.provider, "kb_id": kb_id, "chunks": chunks, "receipts": receipts,
                    "revision": fingerprint([kb_id, keys]), "version_keys": keys}
        token = self._view.set((snapshot, entries, {}))
        try:
            yield self
        finally:
            self._view.reset(token)

    def snapshot(self):
        return self._view.get()[0]

    @property
    def _chunks(self):
        return self.snapshot()["chunks"]

    def _project(self, rows, entries, canonical, domain, limit, *, exact):
        seen, candidates, bindings = set(), [], []
        unmatched = defaultdict(int)
        for row in rows:
            pair = entries.get(row["knowledge_id"])
            if pair is None:
                unmatched["inactive_or_outside_scope"] += 1
                continue
            item, mapping = pair
            native = mapping.get(row["id"])
            if not native:
                unmatched["no_sealed_chunk_binding"] += 1
                continue
            if exact and digest_text(row["content"]) != native["content_sha256"]:
                unmatched["native_text_changed"] += 1
                continue
            for approved in native["canonical"]:
                cid = approved["id"]
                chunk = canonical[cid]
                if cid in seen or (domain and chunk["top_dir"] != domain):
                    continue
                seen.add(cid)
                candidates.append(chunk)
                bindings.append({"canonical_id": cid, "knowledge_id": item["knowledge_id"],
                                 "native_chunk_id": row["id"], "review_sha256": item["review_sha256"],
                                 "matches": approved["claims"], "score": row.get("score")})
                if len(candidates) >= limit:
                    return candidates, bindings, dict(unmatched)
        return candidates, bindings, dict(unmatched)

    def search_lanes(self, intent, domain, limit):
        snapshot, entries, graph_cache = self._view.get()
        kb_id = snapshot["kb_id"]
        canonical = {chunk["id"]: chunk for chunk in snapshot["chunks"]}
        endpoint = f"/knowledge-bases/{kb_id}/hybrid-search"
        request_scope = sorted(entries)
        terms = graph_terms(intent) if self.include_graph else []

        def hybrid(query, option, match_type):
            start = time.perf_counter()
            request = {"query_text": query, "match_count": limit, option: True,
                       "skip_context_enrichment": True, "knowledge_ids": request_scope}
            client = self._client_factory()
            failures = []
            for attempt in range(1, 3):
                try:
                    rows = client.data("POST", endpoint, json=request, timeout=(5, 75)) or []
                except (ConnectTimeout, ReadTimeout, WeKnoraResponseError) as exc:
                    if attempt == 2 or (isinstance(exc, WeKnoraResponseError)
                                        and exc.status not in {429, 502, 503, 504}):
                        raise
                    failures.append(type(exc).__name__)
                    time.sleep(.8)
                else:
                    break
            if any(row["match_type"] != match_type for row in rows):
                raise ValueError("Unexpected WeKnora retrieval lane")
            picks, bindings, skipped = self._project(rows, entries, canonical, domain, limit, exact=True)
            return picks, {"endpoint": endpoint, "query": query, "seconds": time.perf_counter() - start,
                           "native_hits": len(rows), "bindings": bindings, "skipped": skipped, "retries": failures}

        def expansion():
            start = time.perf_counter()
            client = self._client_factory()
            merged, calls = [], []
            for term in terms:
                if term in graph_cache:
                    stored, trace = graph_cache[term]
                    calls.append(dict(trace, status="cached"))
                    merged.append(stored)
                    continue
                for attempt in range(1, 3):
                    try:
                        result = client.graph(kb_id, term)
                    except WeKnoraResponseError as exc:
                        if exc.status not in {429, 502, 503, 504}:
                            raise
                        calls.append({"query": term, "status": "unavailable", "attempt": attempt,
                                      "http_status": exc.status})
                        result = None
                        if attempt == 1:
                            time.sleep(.8)
                    else:
                        break
                if result is None:
                    continue
                if result["knowledge_base_id"] != kb_id:
                    raise ValueError("Graph returned evidence from an unexpected knowledge base")
                hits = result["source_chunks"] or []
                summary = {"query": term, "status": "ok", "source_chunks": [row["id"] for row in hits],
                           "entities": len(result["entities"] or []), "relationships": len(result["relationships"] or [])}
                calls.append(summary)
                graph_cache[term] = hits, summary
                merged.append(hits)
            # Interleave source chunks from the material, edge and method queries.
            rows = [hits[rank] for rank in range(max(map(len, merged), default=0))
                    for hits in merged if rank < len(hits)]
            picks, bindings, skipped = self._project(rows, entries, canonical, domain, limit, exact=False)
            return picks, {"endpoint": f"/knowledge-bases/{kb_id}/graph-search", "calls": calls,
                           "status": "ok" if merged else "unavailable",
                           "seconds": time.perf_counter() - start, "bindings": bindings, "skipped": skipped}

        with ThreadPoolExecutor(max_workers=3) as executor:
            keyword = executor.submit(hybrid, intent.bm25_query, "disable_vector_match", 1)
            vector = executor.submit(hybrid, intent.vector_query, "disable_keywords_match", 0)
            graph = executor.submit(expansion) if terms else None
            kw, kw_trace = keyword.result()
            vec, vec_trace = vector.result()
            extra, graph_trace = graph.result() if graph else ([], {"calls": [], "bindings": [], "seconds": 0})
        trace = {"intent": intent.model_dump(), "provider": self.provider, "kb_id": kb_id,
                 "knowledge_revision": snapshot["revision"], "bm25": kw_trace, "vector": vec_trace,
                 "graph": graph_trace, "keyword_seconds": kw_trace["seconds"], "vector_seconds": vec_trace["seconds"],
                 "graph_seconds": graph_trace["seconds"]}
        return {"bm25": kw, "vector": vec, "graph": extra}, trace

    @staticmethod
    def resolve(chunk, evidence_id, judgment=None):
        item, _ = version(chunk["weknora_version_key"])
        canon = next((part for part in item["spans"] if part["id"] == chunk["id"]), None)
        if not canon or chunk["source"] != item["source"]:
            raise ValueError("Evidence is absent from its exact approved version")
        path = inside(KB_ROOT, item["source"])
        if sha(path) != item["source_sha256"]:
            raise ValueError("Approved evidence changed after indexing")
        claims = {claim_id: item["claims"][claim_id] for claim_id in canon["claims"]}
        locations = [location for claim in claims.values() for location in claim["locations"]]
        card = {"id": evidence_id, "kind": "literature", "chunk_id": chunk["id"], "title": item["title"],
                "source": item["source"], "source_sha256": item["source_sha256"], "doi": item["doi"],
                "text": chunk["content"], "text_kind": "curated_summary", "locations": locations,
                "pdf_available": bool(locations and item["pdf_sha256"]), "pdf_sha256": item["pdf_sha256"],
                "provenance_note": "引用绑定到已审文献版本及原 PDF 页。", "grade": "historical_unclassified",
                "supported_claim": "", "shared_conditions": "", "transfer_limits": "",
                "approved_claim_ids": list(claims), "review_sha256": item["review_sha256"],
                "weknora_kb_id": item["kb_id"], "weknora_knowledge_id": item["knowledge_id"],
                "weknora_version_key": item["key"]}
        if judgment:
            card.update({name: judgment[name] for name in
                         ("grade", "polarity", "supported_claim", "shared_conditions", "transfer_limits")})
        return card


def lanes_for(base, rag, intent, domain):
    if hasattr(base, "search_lanes"):
        return base.search_lanes(intent, domain, rag.options.lane_k)
    keyword, vector, trace = rag._lanes(intent, domain)
    return {"bm25": keyword, "vector": vector}, trace


def lane_weights(lanes):
    return {"bm25": .4, "vector": .4, "graph": .2} if lanes.get("graph") else {"bm25": .5, "vector": .5}
