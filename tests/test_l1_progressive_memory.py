"""Regression tests for changes to the L1 message and memory boundaries."""
from dataclasses import replace
import json

from langchain_core.messages import AIMessage, HumanMessage, ToolMessage
import pytest

from xafs_agent.config import XafsConfig
from xafs_agent.memory.l1_archive import attempts_from_trace, same_spectrum, trace_messages
from xafs_agent.memory.l1_experience import L1ExperienceStore, policy_id
from xafs_agent.memory.l1_progressive import L1RunMemory, MEMORY_TOOL, _recent_exchanges


def _call(name, identifier, args):
    return AIMessage(content="", tool_calls=[{"name": name, "id": identifier, "args": args}])


def test_compaction_keeps_complete_multi_tool_exchanges():
    old = _call("fit_exafs", "one", {})
    broken = AIMessage(content="", tool_calls=[
        {"name": "fit_exafs", "id": "two", "args": {}},
        {"name": "validate_exafs_fit", "id": "lost", "args": {}},
    ])
    read = _call(MEMORY_TOOL, "read", {})
    newest = AIMessage(content="", tool_calls=[
        {"name": "fit_exafs", "id": "three", "args": {}},
        {"name": "validate_exafs_fit", "id": "four", "args": {}},
    ])
    replies = [ToolMessage(content="{}", tool_call_id=identifier) for identifier in ("one", "two", "read", "four", "three")]
    messages = [old, replies[0], HumanMessage(content="host"), broken, replies[1],
                read, replies[2], HumanMessage(content="host"), newest, *replies[3:]]
    assert _recent_exchanges(messages) == [read, replies[2], newest, *replies[3:]]
    assert messages[0:2] == [old, replies[0]]


def test_attempt_joins_validation_to_id_after_interleaving():
    calls = [
        _call("fit_exafs", "a", {"kmin": 2}),
        ToolMessage(content='{"fit_id":"fit_a","fit_ok":true}', tool_call_id="a"),
        _call("fit_exafs", "b", {"kmin": 2}),
        ToolMessage(content='{"fit_id":"fit_b","fit_ok":true}', tool_call_id="b"),
        _call("validate_exafs_fit", "v", {"fit_id": "fit_a"}),
        ToolMessage(content='{"fit_id":"fit_a","verdict":"reject","hard_failures":["gate-x"]}', tool_call_id="v"),
        _call("validate_exafs_fit", "mismatch", {"fit_id": "fit_a"}),
        ToolMessage(content='{"fit_id":"fit_b","verdict":"good"}', tool_call_id="mismatch"),
    ]
    a, b = attempts_from_trace(trace_messages(calls))
    assert (a.number, a.fit_id, a.verdict, a.validation_indexes) == ("A01", "fit_a", "reject", (4, 5))
    assert (b.number, b.fit_id, b.verdict, b.validation) == ("A02", "fit_b", None, None)


def test_bond_length_default_shares_the_current_policy():
    cfg = XafsConfig()
    assert policy_id(cfg) == policy_id(replace(cfg, scientific_options={"requested_quantities": ["bond_length"]}))
    assert policy_id(cfg) != policy_id(replace(cfg, scientific_options={"requested_quantities": ["coordination_number"]}))


def test_same_spectrum_detects_rigid_energy_shift_and_numeric_copy():
    raw = {"bytes": "bytes-A", "numeric": "numeric-A",
           "shape": {"kind": "mu", "axis": [6916.678, 8112.217], "anchors": [0.1, .27, .9]}}
    shifted = {"bytes": "bytes-B", "numeric": "numeric-B",
               "shape": {"kind": "mu", "axis": [6916.878, 8112.417], "anchors": [0.1, .27, .9]}}
    assert same_spectrum(raw, shifted)
    assert same_spectrum(raw, {"bytes": "bytes-C", "numeric": "numeric-A"})
    assert not same_spectrum(raw, {**shifted, "shape": {**shifted["shape"], "anchors": [0.12, .28, .9]}})


def test_working_read_is_bound_and_earlier_messages_remain_archived(tmp_path):
    folder = tmp_path / "run" / "L1" / "memory"
    cfg = replace(XafsConfig(), l1_memory_mode="short", l1_memory_artifact_dir=str(folder))
    state = {"fixed_tool_args": {"fit_exafs": {"absorber": "Cu", "edge": "K", "kmin": 2.0, "kmax": 12.0}},
             "l1_memory_run_id": "real-run-id"}
    session = L1RunMemory(state, cfg)
    messages = [
        HumanMessage(content="fixed task"),
        _call("fit_exafs", "failed", {"kmin": 2.0}),
        ToolMessage(content='{"error_code":"blocked_by_host","error":"unsupported fit"}', tool_call_id="failed"),
        _call("list_exafs_paths", "recent", {}),
        ToolMessage(content='{"paths":[]}', tool_call_id="recent"),
        HumanMessage(content="latest host feedback"),
    ]
    view = session.context("science", messages, 1,
                           dict(phase="bounded_fit_or_report", turns_left=3, fit_calls_left=2, tool_calls_left=4), 3)
    assert messages[1].tool_calls[0]["id"] == "failed"
    assert [m.tool_call_id for m in view if m.type == "tool"] == ["recent"]
    assert view[-1].content == "latest host feedback"
    assert "kmax" in (folder / "working" / "memory.md").read_text(encoding="utf-8")
    args = dict(source="working", entry_id="A01", reason="Compare rejected geometry")
    assert session.read(dict(args, layer="rollout", run_id="real-run-id"), messages)["error_code"] == "summary_required"
    summary = session.read(dict(args, layer="summary"), messages)
    assert "blocked_by_host" in summary["evidence"]
    assert session.read(dict(args, layer="rollout", run_id="wrong-run"), messages)["error_code"] == "unbound_source"
    rollout = session.read(dict(args, layer="rollout", run_id="real-run-id"), messages)
    assert "unsupported fit" in rollout["evidence"]
    rows = [json.loads(line) for line in (folder / "reads.jsonl").read_text(encoding="utf-8").splitlines()]
    assert [r["status"] for r in rows] == ["ok", "summary_required", "ok", "unbound_source", "ok"]
