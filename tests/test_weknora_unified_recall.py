from types import SimpleNamespace

import pytest

from xafs_agent.kb import weknora_recall as recall
from xafs_agent.kb.advanced import SearchIntent


def test_graph_terms_distinguish_material_absorption_edge_and_method():
    intent = SearchIntent(intent_id="q0", topic="test", scope="hypothesis",
                          bm25_query="CoOOH Co L3-edge reverse Monte Carlo",
                          vector_query="Co3O4 EXAFS", fact_references=["INPUT"])
    assert recall.graph_terms(intent) == ["CoOOH", "Co L3-edge", "RMC"]


def test_query_frozen_for_supplement_when_backfill_adds_documents(monkeypatch):
    state = {"kb_id": "library", "versions": {"paper": "v1"}}
    monkeypatch.setattr(recall, "read", lambda path: state if path == recall.ACTIVE else {"kb_id": "library"})

    def version(key):
        return {"key": key, "kb_id": "library", "source": key, "canonical": [{"id": key}],
                "identity": "paper" if key.startswith("v") else "another", "knowledge_id": key,
                "receipt": {"source": key}}, {}

    monkeypatch.setattr(recall, "version", version)
    adapter = recall.WeKnoraRecall()
    with adapter.pin():
        initial = adapter.snapshot()
    state["versions"]["another"] = "later"
    with adapter.for_versions(initial["version_keys"]).pin() as pinned:
        assert pinned.snapshot()["revision"] == initial["revision"]
        assert [row["id"] for row in pinned._chunks] == ["v1"]
    state["versions"]["paper"] = "v2"
    with pytest.raises(ValueError, match="superseded"):
        with adapter.for_versions(initial["version_keys"]).pin():
            pass


def test_projection_excludes_inactive_and_changed_native_text():
    adapter = recall.WeKnoraRecall()
    canonical = {"canonical_chunk": {"id": "canonical_chunk", "top_dir": "electrocatalysis"}}
    index = {"native_chunk": {"content_sha256": recall.digest_text("exact native text"),
                              "canonical": [{"id": "canonical_chunk", "claims": ["accepted_claim"]}]}}
    entries = {"current": ({"knowledge_id": "current", "review_sha256": "review2"}, index)}
    rows = [{"knowledge_id": "superseded", "id": "prior", "content": "historical"},
            {"knowledge_id": "current", "id": "native_chunk", "content": "changed"}]
    assert adapter._project(rows, entries, canonical, "electrocatalysis", 4, exact=True) == (
        [], [], {"inactive_or_outside_scope": 1, "native_text_changed": 1})
    rows.append({"knowledge_id": "current", "id": "native_chunk", "content": "exact native text"})
    results, bindings, counters = adapter._project(rows, entries, canonical, None, 4, exact=True)
    assert [row["id"] for row in results] == ["canonical_chunk"]
    assert bindings[0]["matches"] == ["accepted_claim"]
    assert bindings[0]["review_sha256"] == "review2"


def test_both_retrieval_paths_use_provider_dispatch():
    calls = []
    def search_lanes(intent, domain, limit):
        calls.append((intent, domain, limit))
        return {"bm25": [], "vector": [], "graph": []}, {"provider": "weknora"}

    provider = SimpleNamespace(search_lanes=search_lanes)
    initial = SimpleNamespace(options=SimpleNamespace(lane_k=30))
    supplement = SimpleNamespace(options=SimpleNamespace(lane_k=6))
    for rag in (initial, supplement):
        _, outcome = recall.lanes_for(provider, rag, "intent", "electrocatalysis")
        assert outcome["provider"] == "weknora"
    assert [entry[-1] for entry in calls] == [30, 6]
