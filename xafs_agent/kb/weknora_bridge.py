"""WeKnora client for retrieval from an existing reviewed library."""
from __future__ import annotations

import os
import time
from pathlib import Path
from threading import Lock

import requests

from .structured import read


WORKSPACE = Path(os.environ.get("XAFS_WEKNORA_ROOT") or Path(__file__).resolve().parents[3]).resolve()
KB_ROOT = WORKSPACE / "project/knowledge_base"
STATE = WORKSPACE / "evidence/weknora"
ACCOUNT = Path(os.environ.get("XAFS_WEKNORA_ACCOUNT_FILE") or STATE / "account.json").expanduser()
BASE = (os.environ.get("XAFS_WEKNORA_API") or "http://127.0.0.1:19381/api/v1").rstrip("/")


class WeKnora:
    _login_lock = Lock()
    _token = None
    _refresh_after = 0.0

    def __init__(self):
        self.session = requests.Session()
        self.session.trust_env = False
        self._authorize()

    def _authorize(self, *, rejected=None):
        cls = type(self)
        with cls._login_lock:
            if cls._token is None or time.monotonic() >= cls._refresh_after or cls._token == rejected:
                credentials = read(ACCOUNT)
                result = self.session.post(BASE + "/auth/login",
                                           json={key: credentials[key] for key in ("email", "password")},
                                           timeout=(5, 25))
                result.raise_for_status()
                cls._token = result.json()["token"]
                cls._refresh_after = time.monotonic() + 600
            self.session.headers["Authorization"] = "Bearer " + cls._token

    def request(self, method, path, **options):
        timeout = options.pop("timeout", (5, 50))
        result = self.session.request(method, BASE + path, timeout=timeout, **options)
        if result.status_code == 401:
            self._authorize(rejected=self.session.headers["Authorization"].removeprefix("Bearer "))
            result = self.session.request(method, BASE + path, timeout=timeout, **options)
        if not result.ok:
            raise WeKnoraResponseError(method, path, result.status_code, result.text)
        value = result.json()
        if isinstance(value, dict) and value.get("success") is False:
            raise ValueError(f"WeKnora {method} {path} failed: {str(value)[:600]}")
        return value

    def data(self, method, path, **options):
        result = self.request(method, path, **options)
        return result["data"] if isinstance(result, dict) and "data" in result else result

    def list_all(self, path, **parameters):
        result = []
        for page in range(1, 101):
            body = self.request("GET", path, params={**parameters, "page": page, "page_size": 50})
            rows = body["data"]
            result.extend(rows)
            if not rows or len(result) >= body.get("total", len(result)):
                return result
        raise ValueError(f"Pagination limit while reading {path}")

    def graph(self, kb_id, query, *, max_nodes=50, max_relations=100, max_source_chunks=40,
              timeout=(5, 50)):
        return self.data("POST", f"/knowledge-bases/{kb_id}/graph-search",
                         json={"query": query, "max_nodes": max_nodes, "max_relations": max_relations,
                               "max_source_chunks": max_source_chunks}, timeout=timeout)


class WeKnoraResponseError(ValueError):
    def __init__(self, method, path, status, body):
        self.status = status
        super().__init__(f"WeKnora {method} {path} returned {status}: {body[:600]}")
