"""Knowledge layer of the XAFS agent engine (RAG).

KB = curated literature (evidence sources), methods rules, and
per-material-family reference cards. The retriever is hybrid
(vector + keyword, RRF); the Embedder protocol keeps the embedding model
pluggable (bge-m3 default, synchrotron-specific model planned).

Public surface (importing this package pulls no heavy deps):
    KnowledgeRetriever      hybrid retrieval + incremental index sync
    render_evidence_block   fixed injection template ('' on no hit)
    build_kb_query          L2 pre-retrieval query from fit_data
    BgeM3Embedder           default embedder (lazy torch import)
    clean_document          noise-section removal + whitelisted fixes
    chunk_document          mixed recursive chunking (~3k chars)
"""

from .cleaner import clean_document
from .chunker import chunk_document
from .embedder import BgeM3Embedder, Embedder, collection_name, model_is_cached
from .query_builder import build_kb_query
from .retriever import KnowledgeRetriever, render_evidence_block

__all__ = [
    "BgeM3Embedder",
    "Embedder",
    "KnowledgeRetriever",
    "build_kb_query",
    "chunk_document",
    "clean_document",
    "collection_name",
    "model_is_cached",
    "render_evidence_block",
]
