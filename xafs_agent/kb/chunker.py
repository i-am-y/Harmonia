"""Mixed recursive chunker for the knowledge base (blueprint §10.3).

Chunking rules (approved 2026-09-05 after a corpus audit):
- headers are strong boundaries, but PDF conversions make them unreliable
  (missing in places, coarse elsewhere) so a header section is only a frame;
- inside a section, content is grouped into ATOMIC units — fenced code
  blocks and runs of table lines (``|``) stay whole; everything else is
  paragraphs (blank-line separated);
- units accumulate into chunks up to ``TARGET_CHARS``; a single oversized
  paragraph is split at sentence boundaries; a unit that still overflows is
  hard-cut at a word boundary;
- consecutive chunks of the SAME section carry ``OVERLAP_CHARS`` of tail
  context from the previous chunk (continuity across cut points);
- undersized leftovers (< ``MIN_CHARS``) merge into the previous chunk of
  the same section; tiny standalone sections stay whole (merging across
  section boundaries would mix topics);
- every chunk of a section repeats its header line as context, so a
  retrieved fragment always says which section it came from.

Chunk metadata: ``source`` (posix rel path), ``title``, ``top_dir``
(domain directory = retrieval filter), ``kb_section`` (literature /
methods / reference_cards), ``chunk_index``.
"""

from __future__ import annotations

import re
from pathlib import Path
from typing import Dict, List, Tuple

TARGET_CHARS = 3_000   # retrieval unit target
MIN_CHARS = 600        # merge leftovers below this into the previous chunk
OVERLAP_CHARS = 300    # tail context carried into the next chunk of a section
MAX_UNIT_CHARS = 8_000  # hard cap for a single sentence/table run

_HEADER_RE = re.compile(r"^(#{1,6})\s+(.+)$")
_FENCE_RE = re.compile(r"^```|^~~~")
_TABLE_LINE_RE = re.compile(r"^\s*\|")
_PARAGRAPH_SPLIT_RE = re.compile(r"\n\s*\n+")
_CN_SENT_RE = re.compile(r"(?<=[。；!?！？])\s*")
_EN_SENT_RE = re.compile(r"(?<=[.!?])\s+(?=[A-Z\"'(])")


# ---------------------------------------------------------------------------
# Atomic units
# ---------------------------------------------------------------------------

def _split_atomic_units(lines: List[str]) -> List[str]:
    """Group lines into atomic units: fenced blocks, tables, paragraphs."""
    units: List[str] = []
    i = 0
    n = len(lines)
    while i < n:
        ln = lines[i]
        # Fenced code block: keep whole.
        if _FENCE_RE.match(ln):
            j = i + 1
            while j < n and not _FENCE_RE.match(lines[j]):
                j += 1
            units.append("\n".join(lines[i:j + 1]))
            i = j + 1
            continue
        # Table run: consecutive pipe-leading lines stay whole.
        if _TABLE_LINE_RE.match(ln):
            j = i + 1
            while j < n and _TABLE_LINE_RE.match(lines[j]):
                j += 1
            units.append("\n".join(lines[i:j]))
            i = j
            continue
        # Paragraph: accumulate until a blank line or a table/fence start.
        buf = [ln]
        j = i + 1
        while j < n:
            nxt = lines[j]
            if not nxt.strip():
                break
            if _TABLE_LINE_RE.match(nxt) or _FENCE_RE.match(nxt):
                break
            buf.append(nxt)
            j += 1
        units.append("\n".join(buf).strip())
        i = j
        while i < n and not lines[i].strip():
            i += 1
    return [u for u in units if u.strip()]


def _split_sentences(text: str) -> List[str]:
    """Split a paragraph into sentences on CN then EN boundaries."""
    parts = _CN_SENT_RE.split(text)
    out: List[str] = []
    for p in parts:
        p = p.strip()
        if not p:
            continue
        for q in _EN_SENT_RE.split(p):
            q = q.strip()
            if q:
                out.append(q)
    return out or [text]


# ---------------------------------------------------------------------------
# Chunk assembly within one section
# ---------------------------------------------------------------------------

def _cut_words(text: str, limit: int) -> Tuple[str, str]:
    """Split text near ``limit`` on a whitespace boundary (never mid-word)."""
    if len(text) <= limit:
        return text, ""
    cut = text.rfind(" ", 0, limit + 1)
    if cut < limit // 2:  # no good boundary — hard cut
        cut = limit
    return text[:cut].rstrip(), text[cut:].lstrip()


def _needs_split(unit: str) -> bool:
    """Split units that exceed the target — paragraphs always (sentences),
    tables/fences only past the hard cap (they are atomic by design)."""
    if len(unit) <= TARGET_CHARS:
        return False
    if _FENCE_RE.match(unit) or _TABLE_LINE_RE.match(unit):
        return len(unit) > MAX_UNIT_CHARS
    return True


def _chunk_units(units: List[str], section_header: str) -> List[str]:
    """Assemble units into chunks of the section (header repeated per chunk)."""
    chunks: List[str] = []
    buf = ""
    for unit in units:
        if not buf:
            buf = section_header
        # Oversized unit: flush buffer, then split the unit itself.
        if _needs_split(unit):
            if buf.strip() and buf != section_header:
                chunks.append(buf)
            buf = ""
            for piece in _split_oversized_unit(unit):
                full = "\n\n".join(x for x in (section_header, piece) if x)
                chunks.append(full)
            continue
        candidate = buf + "\n\n" + unit
        if len(candidate) <= TARGET_CHARS:
            buf = candidate
            continue
        if buf.strip() == section_header:
            # Buffer holds only the header (atomic unit is over target):
            # attach it anyway — never emit a header-only chunk.
            buf = candidate
            continue
        # Buffer full: close it (with overlap tail), start next.
        chunks.append(buf)
        tail = _overlap_tail(buf)
        buf = (section_header + "\n\n" + tail) if tail else section_header
        buf += "\n\n" + unit
    if buf.strip():
        chunks.append(buf)
    return chunks


def _split_oversized_unit(unit: str) -> List[str]:
    """Split one oversized paragraph into sentence-sized pieces."""
    if _TABLE_LINE_RE.match(unit) or _FENCE_RE.match(unit):
        lines = unit.splitlines()
        table = bool(_TABLE_LINE_RE.match(unit))
        prefix = lines[:2] if table else lines[:1]
        body = lines[2:] if table else lines[1:-1]
        suffix = [] if table else [lines[-1]]
        pieces, buf = [], list(prefix)
        for line in body:
            if len('\n'.join(prefix + [line] + suffix)) > TARGET_CHARS:
                raise ValueError('Oversized table row/code line requires manual restructuring')
            if len('\n'.join(buf + [line] + suffix)) > TARGET_CHARS:
                pieces.append('\n'.join(buf + suffix))
                buf = list(prefix)
            buf.append(line)
        if len(buf) > len(prefix):
            pieces.append('\n'.join(buf + suffix))
        return pieces
    sents = _split_sentences(unit)
    if len(sents) <= 1:
        return _cut_unit(unit)
    pieces: List[str] = []
    buf = ""
    for s in sents:
        if len(buf) + len(s) + 1 <= TARGET_CHARS:
            buf = (buf + "\n" + s).strip() if buf else s
        else:
            if buf:
                pieces.append(buf)
            if len(s) > TARGET_CHARS:
                pieces.extend(_cut_unit(s))
                buf = ""
            else:
                buf = s
    if buf:
        pieces.append(buf)
    return pieces


def _cut_unit(unit: str) -> List[str]:
    """Hard word-boundary cuts of a unit into <= TARGET pieces."""
    pieces: List[str] = []
    rest = unit
    while len(rest) > TARGET_CHARS:
        head, rest = _cut_words(rest, TARGET_CHARS)
        pieces.append(head)
    if rest:
        pieces.append(rest)
    return pieces


def _overlap_tail(text: str) -> str:
    """Last ~OVERLAP_CHARS of text, cut at a word boundary."""
    if len(text) <= OVERLAP_CHARS:
        return text
    cut = text.rfind(" ", len(text) - OVERLAP_CHARS)
    return (text[cut:].lstrip() if cut >= 0 else text[-OVERLAP_CHARS:])


def _merge_small(chunks: List[str]) -> List[str]:
    """Merge chunks < MIN_CHARS into the previous chunk of the same section.

    Chunks carry their section header as a leading line; we only merge when
    both chunks share that header (same section). Standalone tiny sections
    are kept whole.
    """
    merged: List[str] = []
    for c in chunks:
        if merged and len(c) < MIN_CHARS:
            prev = merged[-1]
            if _chunk_section(prev) == _chunk_section(c):
                merged[-1] = prev.rstrip() + "\n\n" + c.lstrip("\n")
                continue
        merged.append(c)
    return merged


def _chunk_section(chunk: str) -> str:
    """First header line of a chunk ('' when preamble)."""
    for ln in chunk.splitlines():
        if _HEADER_RE.match(ln):
            return ln.strip()
    return ""


# ---------------------------------------------------------------------------
# Public API
# ---------------------------------------------------------------------------

# Small-to-big (parent-child) retrieval: documents at or below this size are
# their own single parent block; larger documents get one parent per section.
# The parent blocks feed INJECTION only — embedding/retrieval stays on the
# child chunks (long-text embeddings lose discriminative power). 10k chars
# ~= 4000 tokens for this corpus (~2.4 chars/token measured on bge-m3).
PARENT_MAX_CHARS = 10_000


def _split_sections(content: str) -> List[Tuple[str, List[str]]]:
    """(header_line, body_lines) pairs; preamble gets an empty header."""
    sections: List[Tuple[str, List[str]]] = []
    cur_header = ""
    cur_lines: List[str] = []
    for ln in content.splitlines():
        m = _HEADER_RE.match(ln)
        if m:
            if cur_lines or cur_header:
                sections.append((cur_header, cur_lines))
            cur_header = ln.strip()
            cur_lines = []  # header kept separately; units carry body only
        else:
            cur_lines.append(ln)  # includes the preamble before header 1
    if cur_lines or cur_header:
        sections.append((cur_header, cur_lines))
    return sections


def _doc_level_parents(content: str) -> bool:
    """Small document (card/method doc) -> ONE parent block (whole doc)."""
    return len(content) <= PARENT_MAX_CHARS


def _parent_id(source_path: str, kind: str, index: int = 0) -> str:
    return f"{source_path}#{kind}{index}"


def _anchor_of(chunk_content: str, max_len: int = 80) -> str:
    """First non-header line of a child chunk — its locator inside the
    parent block (used for [HIT] highlighting on injection)."""
    for line in chunk_content.splitlines():
        line = line.strip()
        if line and not line.startswith("#"):
            return line[:max_len]
    return ""


def extract_parent_blocks(content: str, source_path: str = "") -> List[Dict]:
    """Parent blocks for small-to-big injection.

    Small documents (<= PARENT_MAX_CHARS) map to ONE parent = the whole
    document; larger ones map to one parent per section (header line +
    original body lines, no doc-header prefixing — parents are only read,
    never embedded).
    """
    parts = Path(source_path).as_posix().split("/")
    top_dir = parts[0] if len(parts) >= 2 else ""
    kb_section = parts[1] if len(parts) >= 3 else ""
    title = _extract_title(
        content, Path(source_path).stem if source_path else "unknown")

    if _doc_level_parents(content):
        return [{
            "parent_id": _parent_id(source_path, "doc"),
            "content": content,
            "source": source_path,
            "title": title,
            "top_dir": top_dir,
            "kb_section": kb_section,
        }]

    parents = []
    for i, (header, lines) in enumerate(_split_sections(content)):
        body = "\n".join(lines)
        text = f"{header}\n\n{body}" if header else body
        parents.append({
            "parent_id": _parent_id(source_path, "sec", i),
            "content": text,
            "source": source_path,
            "title": title,
            "top_dir": top_dir,
            "kb_section": kb_section,
        })
    return parents


def chunk_document(content: str, source_path: str = "") -> List[Dict]:
    """Split a cleaned markdown document into child chunks with metadata.

    ``source_path`` must be the POSIX relative path inside the KB root
    (e.g. ``electrocatalysis/literature/x.md``) — the first path segment is
    the retrieval domain, the second the kb section.

    Each child carries ``parent_id`` (matching :func:`extract_parent_blocks`)
    and ``anchor`` (its locator inside the parent) for small-to-big
    injection.
    """
    parts = Path(source_path).as_posix().split("/")
    top_dir = parts[0] if len(parts) >= 2 else ""
    kb_section = parts[1] if len(parts) >= 3 else ""
    title = _extract_title(content, Path(source_path).stem if source_path else "unknown")
    doc_level = _doc_level_parents(content)
    sections = _split_sections(content)

    result: List[Dict] = []
    doc_header = extract_doc_header(content)
    idx = 0
    sec_idx = -1
    for header, lines in sections:
        sec_idx += 1
        units = _split_atomic_units(lines)
        if not units:
            continue
        chunks = _chunk_units(units, header)
        chunks = _merge_small(chunks)
        for c in chunks:
            # Anchor BEFORE the doc_header prefix: it must locate the child's
            # OWN body region inside the parent, not the shared header line.
            anchor = _anchor_of(c)
            if doc_header and c.splitlines()[0].strip() != \
                    doc_header.splitlines()[0].strip():
                c = doc_header + "\n\n" + c
            parent_id = (_parent_id(source_path, "doc")
                         if doc_level else _parent_id(source_path, "sec", sec_idx))
            result.append({
                "content": c,
                "source": source_path,
                "title": title,
                "top_dir": top_dir,
                "kb_section": kb_section,
                "chunk_index": idx,
                "parent_id": parent_id,
                "anchor": anchor,
            })
            idx += 1
    return result


def _extract_title(content: str, fallback: str) -> str:
    for line in content.splitlines():
        m = _HEADER_RE.match(line)
        if m and len(m.group(1)) == 1:
            return m.group(2).strip()
    return fallback.replace("_", " ").title()


_DOC_HEADER_MAX = 300  # max chars of the lead paragraph carried per chunk


def extract_doc_header(content: str, max_chars: int = _DOC_HEADER_MAX) -> str:
    """H1 title + the short lead paragraph right after it (the document
    header). Repeated at the top of every chunk so each fragment keeps its
    document identity — for reference cards this carries the
    "Material family: ..." line, which fills the vocabulary gap that made
    value chunks invisible to lexical/vector retrieval.

    Tables/fences are never collected as the lead paragraph, and the header
    stays within ``max_chars`` (else title only).
    """
    lines = content.splitlines()
    for i, ln in enumerate(lines):
        m = _HEADER_RE.match(ln)
        if m and len(m.group(1)) == 1:
            header = [ln]
            para: List[str] = []
            for nxt in lines[i + 1:]:
                if not nxt.strip():
                    if para:
                        break
                    continue
                if _HEADER_RE.match(nxt) or _TABLE_LINE_RE.match(nxt) or _FENCE_RE.match(nxt):
                    break
                para.append(nxt)
            joined = " ".join(x.strip() for x in para)
            if joined and len(header[0]) + 1 + len(joined) <= max_chars:
                header.append(joined)
            return "\n".join(header).strip()
    return ""
