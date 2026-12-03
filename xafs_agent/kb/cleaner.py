"""Document cleaning for KB ingestion (offline, deterministic).

Two jobs, both conservative by design (blueprint §10.2):

1. Drop publisher boilerplate sections that carry no retrieval signal:
   author contributions, data availability, conflicts of interest,
   acknowledgements, references. A section is dropped only when its HEADER
   line matches; the skip ends at the next header of the same or higher
   level (deeper sub-headers stay inside the dropped section).
2. Fix the one high-frequency, provably-safe PDF-conversion corruption:
   a superscript ``n+`` injected BETWEEN two letters of a word
   (``th2+e`` -> ``the``, ``F2+ig`` -> ``Fig``). Chemistry never writes a
   valence marker inside a word (``Co2+`` / ``Cu+`` are token-final), so the
   pattern has no false positives in this corpus. Everything else — stray
   digits (``th5e+``), mangled superscripts (``−1``), jammed words — is left
   alone: aggressive auto-repair mis-corrects more than it fixes, and the
   reference-card/methods layers carry the clean authoritative content.
"""

from __future__ import annotations

import re
from typing import List

# Header text (normalized: lowercase, single spaces) prefixes to drop.
_NOISE_SECTION_PREFIXES = (
    "author contributions",
    "author contribution",
    "authors contributions",
    "data availability",
    "availability of data",
    "conflicts of interest",
    "conflict of interest",
    "declaration of competing interest",
    "competing interests",
    "acknowledgements",
    "acknowledgments",
    "acknowledgement",
    "acknowledgment",
    "references",
    "notes and references",
    "bibliography",
)

_HEADER_RE = re.compile(r"^(#{1,6})\s+(.+)$")
# Superscript "n+" injected inside a word: th2+e -> the, F2+ig -> Fig.
_CORRUPT_INSIDE = re.compile(r"(?<=[A-Za-z])\d\+(?=[A-Za-z])")


def _normalize_header(text: str) -> str:
    return re.sub(r"[^a-z0-9 ]+", " ", text.lower()).strip()


def is_noise_header(header_text: str) -> bool:
    """Word-prefix match: the header STARTS with one of the noise phrases.

    Word-level (not character-level) so scientific headers like "Reference
    spectra" / "Reference electrodes" survive — they start with the word
    "reference", never "references"; "Data availability statement" still
    matches because its first two words are the phrase.
    """
    norm = _normalize_header(header_text)
    tokens = norm.split()
    return any(
        len(tokens) >= len(p.split())
        and tokens[: len(p.split())] == p.split()
        for p in _NOISE_SECTION_PREFIXES
    )


def clean_document(content: str) -> str:
    """Remove noise sections and apply whitelisted corruption fixes.

    Pure line-based transform: idempotent, header-aware, no LLM.
    """
    lines = content.splitlines()
    out: List[str] = []
    skip_level = 0  # >0: inside a dropped section that started at this level

    for ln in lines:
        m = _HEADER_RE.match(ln)
        if m:
            level = len(m.group(1))
            if skip_level and level <= skip_level:
                skip_level = 0  # back at/beyond the dropped section's level
            if skip_level == 0:
                if is_noise_header(m.group(2)):
                    skip_level = level
                    continue
                out.append(ln)
        elif skip_level == 0:
            out.append(ln)
    text = "\n".join(out)

    # Whitelisted corruption fix (single safe pattern, see module docstring).
    text = _CORRUPT_INSIDE.sub("", text)
    return text


def count_fixes(content: str) -> dict:
    """Count whitelist replacements (tests/audit helper)."""
    return {"inside_word": len(_CORRUPT_INSIDE.findall(content))}
