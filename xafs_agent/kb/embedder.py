"""Embedder abstraction for the knowledge layer.

The retriever only depends on the :class:`Embedder` protocol — never on a
specific model. bge-m3 is the default implementation; the planned
synchrotron-corpus-specific model is a new implementation + config switch,
with zero retriever/index changes (blueprint §10.5).

Model availability is checked BEFORE importing sentence-transformers/torch
(os-only cache probe), so an uncached model degrades to the keyword backend
instead of triggering a surprise multi-GB download.
"""

from __future__ import annotations

import logging
import os
import re
from pathlib import Path
from typing import List, Protocol

logger = logging.getLogger(__name__)


class Embedder(Protocol):
    """Anything that maps texts to normalized vectors.

    ``name`` doubles as the vector-space fingerprint: collections are named
    after it, so a new embedding model automatically lands in a fresh
    collection instead of polluting an incompatible index.
    """

    name: str

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        """Embed a batch of texts into one vector each (same dimension)."""


# ---------------------------------------------------------------------------
# bge-m3 default implementation
# ---------------------------------------------------------------------------

_HF_CACHE_BASES = (
    Path.home() / ".cache" / "huggingface" / "hub",
    Path.home() / ".cache" / "chromadb",
)


def model_is_cached(model_name: str) -> bool:
    """OS-only probe: is the model already on disk (no torch import)?"""
    model_safe = "models--" + model_name.replace("/", "--")
    for base in _HF_CACHE_BASES:
        snapshots = base / model_safe / "snapshots"
        try:
            if snapshots.is_dir() and any(snapshots.iterdir()):
                return True
        except OSError:
            continue
    return False


class BgeM3Embedder:
    """bge-m3 dense embeddings via sentence-transformers (lazy import).

    Imports torch/sentence-transformers only on first embed; a failed import
    or encode raises :class:`RuntimeError` which the retriever catches and
    converts into keyword-only mode.

    Device handling matters: sentence-transformers 5.x defaults to CPU when
    no device is passed even on CUDA boxes — bge-m3 on CPU is pathologically
    slow (minutes per batch), on GPU it is milliseconds. We probe CUDA
    explicitly and pin CPU thread count for the no-GPU fallback.
    """

    def __init__(self, model_name: str = "BAAI/bge-m3", batch_size: int = 4):
        if type(batch_size) is not int or batch_size < 1:
            raise ValueError("Embedding batch_size must be a positive integer")
        self.model_name = model_name
        # Keep padded activations bounded on the project's 8 GB GPU. This
        # changes scheduling only: model, input text and normalization stay fixed.
        self.batch_size = batch_size
        self._model = None

    @property
    def name(self) -> str:
        return self.model_name

    def embed_texts(self, texts: List[str]) -> List[List[float]]:
        if self._model is None:
            try:  # pragma: no cover - heavy import, exercised in acceptance
                import torch
                from sentence_transformers import SentenceTransformer
            except ImportError as exc:
                raise RuntimeError(
                    "sentence-transformers not installed (RAG extra)") from exc
            device = "cuda" if torch.cuda.is_available() else "cpu"
            if device == "cpu":
                # Windows torch threadpools thrash at 100+ threads; pin a
                # sane count for the no-GPU path.
                torch.set_num_threads(min(8, max(1, os.cpu_count() or 4)))
            logger.info("Loading embedding model %s (%s) ...",
                        self.model_name, device)
            self._model = SentenceTransformer(self.model_name, device=device, local_files_only=True)
        vectors = self._model.encode(
            list(texts),
            normalize_embeddings=True,
            batch_size=self.batch_size,
            show_progress_bar=False,
        )
        return [v.tolist() for v in vectors]


# ---------------------------------------------------------------------------
# Fingerprint helpers
# ---------------------------------------------------------------------------

def fingerprint(model_name: str) -> str:
    """Sanitize a model name into a collection-name token."""
    return re.sub(r"[^a-z0-9]+", "-", model_name.lower()).strip("-")


def collection_name(kb_path, model_name: str, digest_len: int = 8) -> str:
    """Vector collection for (kb dir, embedding model).

    Two fingerprints, not one: the model selects the vector space (mixing
    spaces is invalid), the resolved KB path prevents two knowledge bases on
    one machine from silently sharing a collection.
    """
    import hashlib

    kb_digest = hashlib.md5(
        str(Path(kb_path).expanduser().resolve()).encode("utf-8")
    ).hexdigest()[:digest_len]
    return f"kb__{fingerprint(model_name)}__{kb_digest}"
