"""Immutable per-attempt artifacts, with an optional engine run context."""

from contextlib import contextmanager
from contextvars import ContextVar
import json
from pathlib import Path
from uuid import uuid4

_RUN_ID = ContextVar("xafs_run_id", default=None)
_ARTIFACT_ROOT = ContextVar("xafs_artifact_root", default='')


@contextmanager
def analysis_run(run_id=None, artifact_root=''):
    run_id = run_id or uuid4().hex
    token = _RUN_ID.set(run_id)
    root_token = _ARTIFACT_ROOT.set(artifact_root)
    try:
        yield run_id
    finally:
        _RUN_ID.reset(token)
        _ARTIFACT_ROOT.reset(root_token)


def new_attempt(exafs_path: str) -> dict:
    run_id = _RUN_ID.get() or uuid4().hex
    attempt_id = uuid4().hex
    base = Path(_ARTIFACT_ROOT.get()).expanduser().resolve() if _ARTIFACT_ROOT.get() else Path(exafs_path).resolve().parent / '.xafs_runs'
    directory = base / run_id / attempt_id
    directory.mkdir(parents=True, exist_ok=False)
    return {"run_id": run_id, "attempt_id": attempt_id,
            "artifact_dir": str(directory)}


def save_json(directory: str, name: str, data: dict) -> str:
    """Create a new artifact; accidentally overwriting an attempt is an error."""
    path = Path(directory) / name
    with path.open("x", encoding="utf-8") as stream:
        json.dump(data, stream, ensure_ascii=False, indent=2)
    return str(path)
