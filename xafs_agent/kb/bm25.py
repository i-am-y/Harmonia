"""Okapi BM25 keyword scoring for the knowledge layer.

Why BM25 (and not the Jaccard scorer inherited from the old project's
fallback): BM25 is the industry-standard lexical ranking — IDF weights rare
terms (``foil``, ``perovskite``) over corpus-common ones (``cu``,
``first``), saturates term-frequency contributions, and normalizes by
document length. It replaces the hand-rolled Jaccard + title/phrase bonus
scorer so the keyword leg matches standard practice.

Zero-hit semantics fall out of the math: a document sharing no token with
the query scores 0 and is never a candidate — no absolute threshold needed.

Corpus statistics (df, avgdl) are precomputed once per chunk list; scoring
a query is a full linear scan, which is trivial at this corpus size
(hundreds of chunks) and keeps the implementation dependency-free.
"""

from __future__ import annotations

import math
import re
from collections import Counter
from typing import Dict, List, Tuple

# Okapi BM25 defaults (standard literature values).
_K1 = 1.5
_B = 0.75

_TOKEN_RE = re.compile(r"[a-zA-Z0-9]+")

# Query/document words that carry no lexical signal. Filtering happens on
# BOTH sides (query + document) so df statistics stay consistent.
_STOP = {"the", "a", "an", "of", "to", "in", "for", "and", "or", "on", "with",
         "from", "that", "this", "is", "are", "was", "were", "by", "at", "as",
         "it", "its", "we", "our", "their", "fig", "figure", "figs", "et",
         "al", "doi", "https", "http", "www", "ref", "s1", "s2", "table"}


def tokenize(text: str) -> List[str]:
    """English/formula tokens and Chinese bigrams; retain one-letter elements."""
    text = (text or "").translate(str.maketrans("₀₁₂₃₄₅₆₇₈₉", "0123456789")).lower()
    tokens = [t for t in _TOKEN_RE.findall(text)
              if t not in _STOP and (len(t) > 1 or t in {'h','b','c','n','o','f','p','s','k','v','y','i','w','u'})]
    for run in re.findall(r"[\u4e00-\u9fff]+", text):
        tokens.extend(run[i:i + 2] for i in range(len(run) - 1))
    return tokens


class BM25Index:
    """Precomputed BM25 statistics over a static chunk list.

    ``score(query_text)`` returns ranked ``(score, chunk)`` pairs with
    score > 0, highest first — documents with no shared token are absent.
    """

    def __init__(self, chunks: List[Dict]):
        self._chunks = chunks
        self._doc_tf: List[Counter] = []
        self._doc_len: List[int] = []
        self._n = len(chunks)
        df: Counter = Counter()
        total_len = 0
        for c in chunks:
            toks = tokenize(c.get("content", ""))
            self._doc_tf.append(Counter(toks))
            length = len(toks)
            self._doc_len.append(length)
            total_len += length
            df.update(set(toks))  # presence count: one per unique token
        self._df = df
        self._avgdl = total_len / self._n if self._n else 0.0

    def score(self, query_text: str) -> List[Tuple[float, Dict]]:
        qtf = Counter(tokenize(query_text))
        if not qtf:
            return []
        scored = []
        for i, chunk in enumerate(self._chunks):
            s = self._score_doc(qtf, i)
            if s > 0.0:
                scored.append((s, chunk))
        scored.sort(key=lambda x: x[0], reverse=True)
        return scored

    def _score_doc(self, qtf: Counter, doc_index: int) -> float:
        tf = self._doc_tf[doc_index]
        length = self._doc_len[doc_index]
        if length == 0:
            return 0.0
        total = 0.0
        for term, qn in qtf.items():
            f = tf.get(term, 0)
            if f == 0:
                continue
            doc_freq = self._df.get(term, 0)
            idf = math.log(1.0 + (self._n - doc_freq + 0.5) / (doc_freq + 0.5))
            denom = f + _K1 * (1.0 - _B + _B * length / self._avgdl)
            total += idf * (f * (_K1 + 1.0)) / denom * qn
        return total
