"""Project the complete L1 state into an indexed, bounded model context."""
from __future__ import annotations

import json
from pathlib import Path
import sqlite3
from typing import Literal

from langchain_core.messages import HumanMessage, SystemMessage
from langchain_core.tools import StructuredTool
from pydantic import BaseModel, ConfigDict, Field

from ..kb.audited_deepseek import atomic_json
from .l1_archive import (FileRef, WINDOW_KEYS, attempts_from_trace, exact_summary, json_text,
                         rollout_md, spectrum_identity, summary_md, trace_messages, write_md)
from .l1_experience import (L1ExperienceStore, card_summary_md, matched_trigger,
                            policy_id, ref_from_card)


MODES = ("baseline", "short", "direct", "progressive")
MAX_OPEN_EXPERIENCES = 3
MEMORY_TOOL = "read_l1_memory"
GUIDE = (
    "L1 memory is historical evidence and an index for this run. Do not treat a past fit "
    "as a measurement of the current spectrum. Follow fixed settings, current receipts, "
    "validation and the report schema. Earlier tool exchanges are archived by attempt ID. "
    "Read a working summary using the attempt ID when an earlier change or gate matters. "
    "To check exact raw evidence, first read the summary, then request rollout with its run_id "
    "and fit_id. Use the experience index to choose at most a few matching summaries before "
    "a scientifically justified retry. Only preflight or currently observed triggers apply. "
    "Use the existing recent results when sufficient. A memory read spends a tool request."
)


class MemoryInput(BaseModel):
    model_config = ConfigDict(extra="forbid")
    source: Literal["working", "experience"]
    layer: Literal["summary", "rollout"]
    entry_id: str = Field(min_length=1, max_length=112, description="Working attempt ID A01 or exact experience ID including @version")
    reason: str = Field(min_length=1, max_length=240, description="What observed issue or missing evidence motivates this read")
    run_id: str | None = Field(default=None, max_length=100, description="Exact source run ID for rollout")
    fit_id: str | None = Field(default=None, max_length=64, description="Exact source fit ID for rollout, null only when a working attempt returned none")


def _unbound_memory_tool(**_):
    raise RuntimeError("L1 memory requires the current run's context")


def memory_tool():
    return StructuredTool.from_function(
        _unbound_memory_tool, name=MEMORY_TOOL, args_schema=MemoryInput,
        description="Read a scoped summary or the raw evidence view referenced by an already opened summary. "
                    "Use only identifiers shown by memory.md or the summary. Supply a specific reason.",
    )


def _recent_exchanges(messages):
    """Retain the last complete scientific exchange and its newest memory exchange."""
    latest_science = latest_memory = None
    offset = 0
    while offset < len(messages):
        response = messages[offset]
        calls = getattr(response, "tool_calls", None) or []
        offset += 1
        if not calls:
            continue
        replies = []
        while offset < len(messages) and messages[offset].type == "tool":
            replies.append(messages[offset])
            offset += 1
        if sorted(call["id"] for call in calls) != sorted(reply.tool_call_id for reply in replies):
            continue
        exchange = (offset, [response, *replies])
        if any(call["name"] == MEMORY_TOOL for call in calls):
            latest_memory = exchange
        if any(call["name"] != MEMORY_TOOL for call in calls):
            latest_science = exchange
    ordered = {ex[0]: ex[1] for ex in (latest_science, latest_memory) if ex}
    return [message for end in sorted(ordered) for message in ordered[end]]


class L1RunMemory:
    def __init__(self, state, config):
        self.mode = config.l1_memory_mode
        self.run_id = state["l1_memory_run_id"]
        self.folder = Path(config.l1_memory_artifact_dir)
        self.folder.mkdir(parents=True, exist_ok=False)
        self.trace_path = self.folder.parent.parent / "L1_result.json"
        self.audit_path = self.folder / "reads.jsonl"
        self.policy = policy_id(config)
        self.turn = 0
        self.trace = []
        self.attempts = []
        self.opened = {"working": set(), "experience": set()}
        self.fixed = state["fixed_tool_args"]["fit_exafs"]
        self.windows = {key: self.fixed[key] for key in WINDOW_KEYS if key in self.fixed}
        self.scope = {"domain": state.get("domain", config.domain), "absorber": self.fixed["absorber"],
                      "edge": self.fixed["edge"], "material": state.get("material_family") or ""}
        self.revision, self.cards, self.excluded, self.experience_error = None, {}, {}, None
        self.direct_cards = []
        if self.mode in {"direct", "progressive"}:
            self._freeze(config.memory_dir)

    def _freeze(self, memory_dir):
        try:
            spectrum = spectrum_identity(self.fixed["exafs_path"], self.fixed, {})
            self.revision, self.cards, self.excluded = L1ExperienceStore(memory_dir).freeze(
                self.scope, spectrum, self.policy)
        except (OSError, TypeError, ValueError, sqlite3.Error) as exc:
            self.experience_error = type(exc).__name__
        atomic_json(self.folder / "experience" / "snapshot.json", {
            "revision": self.revision, "scope": self.scope, "policy": self.policy,
            "entries": self.cards, "excluded": self.excluded, "error": self.experience_error,
        })
        lines = [f"# Long-term experience memory\nFrozen revision {self.revision or 'unavailable'}"]
        lines.extend(f"- {card['id']} | {card['material']} | {card['absorber']} {card['edge']} | {card['trigger']}"
                     for card in self.cards.values())
        if not self.cards:
            lines.append("No approved experience matches the confirmed material and absorption edge.")
        self.experience_index = "\n".join(lines)
        write_md(self.folder / "experience" / "memory.md", self.experience_index)
        if self.mode == "direct":
            for card in self.cards.values():
                try:
                    self.direct_cards.append(self._experience_summary(card))
                except (OSError, ValueError) as exc:
                    self._audit("experience", "summary", card["id"], "direct preload", "stale_source",
                                detail=type(exc).__name__)

    def _sync(self, messages):
        self.trace = trace_messages(messages)
        self.attempts = attempts_from_trace(self.trace)

    def _audit(self, source, layer, entry_id, reason, status="ok", **fields):
        row = dict(run_id=self.run_id, turn=self.turn, source=source, layer=layer, entry_id=entry_id,
                   reason=reason, status=status, **fields)
        with self.audit_path.open("a", encoding="utf-8") as stream:
            stream.write(json_text(row) + "\n")

    def _working_index(self, state):
        latest = max((a for a in self.attempts if a.validation_indexes),
                     key=lambda a: a.validation_indexes[1], default=None)
        lines = [
            f"# Working memory\nRun {self.run_id} | phase {state['phase']}",
            f"Confirmed window/settings {json_text(self.windows)}",
            f"Remaining model / fit / tool requests {state['turns_left']} / "
            f"{state['fit_calls_left']} / {state['tool_calls_left']}",
            f"Latest bound verdict {latest.verdict} on {latest.fit_id}" if latest else "Latest bound verdict pending",
            "Attempts in dispatch order",
        ]
        for a in self.attempts:
            fit_id = a.fit_id or "-"
            result = a.verdict or a.fit.get("error_code") or "awaits_validation"
            model = a.settings().get("model_id")
            lines.append(f"- {a.number} | {fit_id} | {model or 'host default model'} | {result}")
        return "\n".join(lines)

    def context(self, system_prompt, messages, base_count, execution_state, turn):
        self.turn = turn
        self._sync(messages)
        index = self._working_index(execution_state)
        write_md(self.folder / "working" / "memory.md", index)
        self._audit("working", "memory", self.run_id, "current L1 execution state",
                    attempt_numbers=[a.number for a in self.attempts])
        prefix = [SystemMessage(content=system_prompt + "\n\n" + GUIDE), *messages[:base_count]]
        if self.mode in {"direct", "progressive"}:
            prefix.append(HumanMessage(content=self.experience_index))
            self._audit("experience", "memory", self.revision, "frozen material and absorption edge index",
                        status="unavailable" if self.experience_error else "ok" if self.cards else "no_match",
                        source_ids=list(self.cards), excluded=self.excluded)
            if self.mode == "direct" and self.direct_cards:
                prefix.append(HumanMessage(content="\n\n".join(self.direct_cards)))
                for identifier in sorted(self.opened["experience"]):
                    self._audit("experience", "summary", identifier, "direct injection of all scoped cards",
                                source_ids=self._source_ids(self.cards[identifier]))
        tail = messages[base_count:]
        repairs = [m for m in tail if m.type == "human" and m.content.startswith("[FINAL_REPORT_REPAIR]")]
        return [*prefix, HumanMessage(content=index), *_recent_exchanges(tail), *repairs[-1:], messages[-1]]

    @staticmethod
    def _source_ids(card):
        return [{"run_id": row["run_id"], "fit_id": row["fit_id"]} for row in card["sources"]]

    def _trigger_codes(self):
        codes = {"preflight"}
        for attempt in self.attempts:
            fit, validation = attempt.fit, attempt.validation or {}
            current = exact_summary(fit, validation)
            verdict = current["verdict"]
            if verdict:
                codes.add(verdict)
            if current["failure_code"]:
                codes.add(current["failure_code"])
            codes.update(current["hard_failures"])
            codes.update(validation.get("soft_warnings", []))
        return codes

    def _experience_summary(self, card):
        for row in card["sources"]:
            ref_from_card(card, row["run_id"], row["fit_id"]).read()
        text = card_summary_md(card)
        write_md(self.folder / "experience" / card["id"] / "summary.md", text)
        self.opened["experience"].add(card["id"])
        return text

    def _read_experience(self, args):
        identifier = args.entry_id
        card = self.cards.get(identifier)
        if card is None:
            return "not_in_frozen_index", None, []
        sources = self._source_ids(card)
        if args.layer == "summary":
            if self.mode == "progressive" and not matched_trigger(card, self._trigger_codes()):
                return "trigger_not_observed", None, sources
            opened = self.opened["experience"]
            if identifier not in opened and len(opened) >= MAX_OPEN_EXPERIENCES and self.mode == "progressive":
                return "experience_read_limit", None, sources
            return "ok", self._experience_summary(card), sources
        if identifier not in self.opened["experience"]:
            return "summary_required", None, sources
        try:
            ref = ref_from_card(card, args.run_id, args.fit_id)
        except KeyError:
            return "unbound_source", None, sources
        attempt, fit, validation = ref.read()
        text = rollout_md(ref.run_id, attempt, ref.trace.path, fit, validation, ref.fit.sha256)
        write_md(self.folder / "experience" / identifier / ref.fit_id / "rollout.md", text)
        return "ok", text, [{"run_id": ref.run_id, "fit_id": ref.fit_id}]

    def _read_working(self, args):
        attempt = next((a for a in self.attempts if a.number == args.entry_id), None)
        if attempt is None:
            return "unknown_attempt", None, []
        sources = [{"run_id": self.run_id, "fit_id": attempt.fit_id, "attempt": attempt.number}]
        folder = self.folder / "working" / attempt.number
        if args.layer == "summary":
            index = self.attempts.index(attempt)
            text = summary_md(attempt, self.run_id, self.attempts[index - 1] if index else None)
            write_md(folder / "summary.md", text)
            self.opened["working"].add(attempt.number)
            return "ok", text, sources
        if attempt.number not in self.opened["working"]:
            return "summary_required", None, sources
        if args.run_id != self.run_id or args.fit_id != attempt.fit_id:
            return "unbound_source", None, sources
        fit, validated, digest = None, None, None
        if attempt.fit_id:
            digest = attempt.fit["full_fit_sha256"]
            fit = FileRef.pin(attempt.fit["full_fit_file"], digest).read()
            if fit.get("run_id") != self.run_id or fit.get("fit_id") != attempt.fit_id:
                raise ValueError("Fit receipt belongs to another run or attempt")
            validation_path = (attempt.validation or {}).get("validation_file")
            if validation_path:
                validated = FileRef.pin(validation_path).read()
                original = {k: v for k, v in attempt.validation.items() if k != "validation_file"}
                if original != validated:
                    raise ValueError("Validation artifact differs from state receipt")
            if exact_summary(fit, validated or attempt.validation) != exact_summary(attempt.fit, attempt.validation):
                raise ValueError("Native fit values differ from working state")
        text = rollout_md(self.run_id, attempt, self.trace_path, fit, validated, digest)
        write_md(folder / "rollout.md", text)
        return "ok", text, sources

    def read(self, args, messages):
        args = MemoryInput.model_validate(args)
        self._sync(messages)
        read = self._read_working if args.source == "working" else self._read_experience
        try:
            status, text, sources = read(args)
        except (OSError, KeyError, ValueError) as exc:
            status, text, sources = "source_unavailable", None, []
            detail = type(exc).__name__
        else:
            detail = None
        self._audit(args.source, args.layer, args.entry_id, args.reason, status,
                    source_ids=sources, requested_run_id=args.run_id, requested_fit_id=args.fit_id,
                    detail=detail)
        if status != "ok":
            return {"error_code": status, "entry_id": args.entry_id}
        return {"entry_id": args.entry_id, "layer": args.layer, "evidence": text}

    def finish(self, messages, execution_state, status):
        self._sync(messages)
        write_md(self.folder / "working" / "memory.md", self._working_index(
            dict(execution_state, phase=f"terminal/{status['state']}")))
        return {"schema_version": "xafs-l1-memory-v1", "run_id": self.run_id, "mode": self.mode,
                "directory": str(self.folder), "read_log": str(self.audit_path),
                "experience_revision": self.revision, "experience_error": self.experience_error,
                "attempts": [{"number": a.number, "fit_id": a.fit_id, "verdict": a.verdict,
                              "fit_trace_positions": list(a.fit_indexes),
                              "validation_trace_positions": list(a.validation_indexes) if a.validation_indexes else None}
                             for a in self.attempts]}
