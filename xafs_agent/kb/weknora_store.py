"""File layout for reading reviewed evidence versions during WeKnora retrieval."""
from hashlib import sha256

from .weknora_bridge import KB_ROOT, STATE, WeKnora


SETTINGS = STATE / "unified_scope.json"
ACTIVE = STATE / "active_versions.json"


def digest_text(text):
    return sha256(text.encode("utf-8")).hexdigest()


def import_path(key):
    return STATE / "unified_imports" / f"{key}.json"


def mapping_path(knowledge_id):
    return STATE / "unified_chunks" / f"{knowledge_id}.json"
