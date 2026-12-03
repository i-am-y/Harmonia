"""Deterministic resolver for the project-local Skill registry.

The resolver records which capability contract applies to a pipeline event.
It does not claim that a remote language model loaded a Codex ``SKILL.md``;
that distinction is preserved in every receipt.
"""
from __future__ import annotations

import json
from pathlib import Path
from typing import Any

from ..operations.common import digest


REGISTRY_SCHEMA = "xafs-skill-registry-v1"
RECEIPT_SCHEMA = "xafs-skill-resolution-v1"


def project_root() -> Path:
    return Path(__file__).resolve().parents[2]


def registry_path(root: str | Path | None = None) -> Path:
    return Path(root or project_root()).resolve() / "skills" / "registry.json"


def load_registry(root: str | Path | None = None) -> dict[str, Any]:
    path = registry_path(root)
    value = json.loads(path.read_text(encoding="utf-8-sig"))
    if value.get("schema_version") != REGISTRY_SCHEMA:
        raise ValueError(f"unsupported skill registry schema: {value.get('schema_version')}")
    rows = value.get("skills")
    if not isinstance(rows, list) or not rows:
        raise ValueError("skill registry must contain a nonempty skills list")
    names = [row.get("name") for row in rows]
    if any(not isinstance(name, str) or not name for name in names):
        raise ValueError("every skill must have a name")
    if len(names) != len(set(names)):
        raise ValueError("duplicate skill name")
    triggers: dict[str, str] = {}
    for row in rows:
        for event in row.get("triggers") or []:
            owner = triggers.setdefault(event, row["name"])
            if owner != row["name"]:
                raise ValueError(f"overlapping trigger {event}: {owner}, {row['name']}")
    value["registry_path"] = str(path)
    value["registry_sha256"] = digest(path)
    return value


def resolve_event(event: str, *, root: str | Path | None = None,
                  context: dict[str, Any] | None = None) -> dict[str, Any]:
    if not isinstance(event, str) or not event:
        raise ValueError("event must be a nonempty string")
    registry = load_registry(root)
    matched = [row["name"] for row in registry["skills"]
               if event in (row.get("triggers") or [])]
    blocked = [row["name"] for row in registry["skills"]
               if event in (row.get("non_triggers") or [])]
    return {
        "schema_version": RECEIPT_SCHEMA,
        "event": event,
        "matched_skills": matched,
        "blocked_skills": blocked,
        "overlap": len(matched) > 1,
        "registry_version": registry.get("registry_version"),
        "registry_sha256": registry["registry_sha256"],
        "context": dict(context or {}),
        "meaning": (
            "Project capability contract resolution; this is not evidence "
            "that a remote LLM loaded a Codex SKILL.md file."
        ),
    }


def trigger_matrix(*, root: str | Path | None = None) -> list[dict[str, Any]]:
    registry = load_registry(root)
    rows = []
    for skill in registry["skills"]:
        for event in skill.get("triggers") or []:
            receipt = resolve_event(event, root=root)
            rows.append({
                "event": event,
                "expected": skill["name"],
                "matched": receipt["matched_skills"],
                "pass": receipt["matched_skills"] == [skill["name"]],
            })
    return rows
