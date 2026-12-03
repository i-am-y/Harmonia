"""L2 pre-retrieval query construction (blueprint §10.4).

The interpretation expert does not think up its own retrieval queries —
the engine builds them from the FIT RESULT itself (the strongest signal of
what the interpretation must compare against). Numbers are deliberately
excluded: rare tokens embed poorly and this run's fitted values are not
what the KB should return (it should return the literature's values for
the same system).

Query de-noising (2026-09-05): when a material family is known it is the
system anchor, and the free-text context contributes only what it adds
beyond the family/absorber — generic application words (OER, benchmark,
reference, ...) and duplicated words are dropped, capped at 3 terms. Those
context words were the main vector-dilution source (a Cu-foil query was
being dragged toward electrocatalysis papers). Without a family, the
context is the anchor and keeps up to 8 terms.

Inputs: fitted shells (backscatterer pairs, shell order), material
context/family, absorber element. Output: a compact term list.
"""

from __future__ import annotations

import re
from typing import Any, Dict, Optional

_MAX_TERMS = 18
_CONTEXT_TERMS_NO_FAMILY = 8
_CONTEXT_TERMS_WITH_FAMILY = 3

# Application/boilerplate words that are corpus-wide (low retrieval value)
# and dilute the vector query — dropped from the context contribution.
_QUERY_STOP = {
    "oer", "orr", "her", "electrocatalyst", "electrocatalysis", "benchmark",
    "reference", "sample", "standard", "catalyst", "catalysts", "electrode",
    "electrodes", "performance", "test", "testing", "measurement", "data",
    "spectrum", "spectra", "analysis", "study", "material", "materials",
}


def _clean_terms(text: str, limit: int) -> list:
    """Tokenize free text into lowercased words, capped and deduped."""
    seen, out = set(), []
    for w in re.findall(r"[A-Za-z][A-Za-z0-9\-]*|[\u4e00-\u9fff]+", text or ""):
        key = w.lower()
        if key not in seen:
            seen.add(key)
            out.append(key)
        if len(out) >= limit:
            break
    return out


def build_kb_query(fit_data: Optional[Dict[str, Any]] = None,
                   material_context: str = "",
                   material_family: str = "",
                   absorber: str = "") -> str:
    """Compose the literature-evidence query from fit + material facts.

    Priority order: material family (the system anchor when known), then the
    fitted shell composition (which scatterer pairs at which coordination
    shell?), then absorber/generic descriptors that anchor EXAFS literature.
    The free-text context is de-noised: when a family exists it contributes
    only non-stop, non-duplicate terms (max 3) — otherwise it anchors with
    up to 8 terms.
    """
    absorber = absorber or (fit_data or {}).get("absorber", "")
    parts: list = []
    # Reserve chemical identity before free text can exhaust the term budget.
    if absorber:
        parts.append(absorber)
    shells = [s for s in (fit_data or {}).get("shells", [])
              if s.get("scattering_type") != "multiple" and s.get("backscatterer")]
    pairs = list(dict.fromkeys(
        f"{absorber}-{s['backscatterer']}" if absorber else s['backscatterer']
        for s in shells))
    if pairs:
        parts.append(" ".join(pairs[:3]))
    if material_family:
        parts.append(material_family)
        anchor_words = _clean_terms(material_family, limit=8)
        if absorber:
            anchor_words.extend(_clean_terms(absorber, limit=2))
        anchor = set(anchor_words)
        context_terms = [
            t for t in _clean_terms(material_context, limit=64)
            if t not in anchor and t not in _QUERY_STOP
        ][:_CONTEXT_TERMS_WITH_FAMILY]
        if context_terms:
            parts.append(" ".join(context_terms))
    elif material_context:
        parts.append(material_context)
    for i, sh in enumerate(shells[:3]):
        bs = sh.get("backscatterer", "")
        if not bs:
            continue
        # A selected path may come from any radial window; its list position
        # does not establish a physical coordination-shell order.
        shell_word = "shell"
        parts.append(f"{shell_word} {bs} coordination bond length")
    if shells:
        parts.append("EXAFS")

    seen, terms = set(), []
    for p in parts:
        for w in _clean_terms(p, limit=8):
            if w in seen:
                continue
            seen.add(w)
            terms.append(w)
        if len(terms) >= _MAX_TERMS:
            break
    return " ".join(terms[: _MAX_TERMS])
