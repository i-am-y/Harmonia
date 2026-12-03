"""Read-only pointers into native L1 tool traces and per-fit receipts."""
from __future__ import annotations

from dataclasses import asdict, dataclass
from hashlib import sha256
import json
from pathlib import Path
from typing import Any


WINDOW_KEYS = ("kmin", "kmax", "rmin", "rmax", "kweight", "rbkg")
CHANGE_KEYS = (*WINDOW_KEYS, "model_id")


def json_text(value: Any) -> str:
    return json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False)


def file_digest(path: str | Path) -> str:
    with Path(path).open("rb") as stream:
        digest = sha256()
        for block in iter(lambda: stream.read(1024 * 1024), b""):
            digest.update(block)
    return digest.hexdigest()


def write_md(path: Path, text: str) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_suffix(".tmp")
    temp.write_text(text.rstrip() + "\n", encoding="utf-8")
    temp.replace(path)


def spectrum_identity(path: str, columns: dict, axis_options: dict) -> dict:
    """Hash the actual scientific input and its normalized numerical array."""
    import numpy as np
    from ..science.reader import read_xas_group

    keys = ("energy_col", "mu_col", "mu_mode", "i0_col", "it_col")
    group, kind = read_xas_group(path, **{k: columns[k] for k in keys if k in columns},
                                **axis_options)
    axis, signal = (group.energy, group.mu) if kind == "mu" else (group.k, group.chi)
    values = np.column_stack((axis, signal)).astype("<f8")
    values[values == 0] = 0.0  # -0.0 and 0.0 represent the same spectrum.
    span = float(np.ptp(signal))
    normalized = (signal - signal.min()) / span if span else signal * 0
    anchors = np.linspace(axis[0], axis[-1], 65)
    return {
        "bytes": file_digest(path), "numeric": sha256(kind.encode() + values.tobytes()).hexdigest(),
        "shape": {"kind": kind, "axis": [float(axis[0]), float(axis[-1])],
                  "anchors": np.interp(anchors, axis, normalized).round(10).tolist()},
    }


def same_spectrum(left: dict, right: dict) -> bool:
    if any(left[k] == right[k] for k in ("bytes", "numeric")):
        return True
    a, b = left.get("shape"), right.get("shape")
    if not a or not b or a["kind"] != b["kind"]:
        return False
    a_min, a_max = a["axis"]
    b_min, b_max = b["axis"]
    # Apparent duplicates can have undergone a rigid energy calibration shift.
    offset_tol, span_tol = (2.0, 0.01) if a["kind"] == "mu" else (0.001, 0.0001)
    return (abs(a_min - b_min) <= offset_tol
            and abs((a_max - a_min) - (b_max - b_min)) <= span_tol
            and max(abs(x - y) for x, y in zip(a["anchors"], b["anchors"])) <= 1e-5)


def trace_messages(messages) -> list[dict]:
    """Same evidence representation exposed by the native AnalysisResult."""
    return [{
        "type": m.type, "content": m.content, "tool_call_id": getattr(m, "tool_call_id", None),
        "tool_calls": getattr(m, "tool_calls", []),
    } for m in messages if m.type == "tool" or getattr(m, "tool_calls", None)]


@dataclass
class Attempt:
    number: str
    fit_call: dict
    fit: dict
    fit_indexes: tuple[int, int]
    validation: dict | None = None
    validation_call: dict | None = None
    validation_indexes: tuple[int, int] | None = None

    @property
    def fit_id(self):
        return self.fit.get("fit_id")

    @property
    def verdict(self):
        return (self.validation or {}).get("verdict")

    def settings(self):
        args = self.fit.get("fit_inputs") or self.fit_call["args"]
        return {k: args[k] for k in CHANGE_KEYS if k in args}


def attempts_from_trace(trace: list[dict]) -> list[Attempt]:
    pending = {}
    attempts = []
    fits = {}
    for index, row in enumerate(trace):
        for call in row.get("tool_calls", ()):
            if call["name"] in {"fit_exafs", "validate_exafs_fit"}:
                pending[call["id"]] = (index, call)
        if row["type"] != "tool" or row.get("tool_call_id") not in pending:
            continue
        request_index, call = pending.pop(row["tool_call_id"])
        body = row["content"]
        if isinstance(body, str):
            try:
                body = json.loads(body)
            except ValueError:
                body = {"unparsed_tool_receipt": body}
        if not isinstance(body, dict):
            body = {"unparsed_tool_receipt": body}
        if call["name"] == "fit_exafs":
            attempt = Attempt(f"A{len(attempts) + 1:02}", call, body, (request_index, index))
            attempts.append(attempt)
            if attempt.fit_id:
                fits[attempt.fit_id] = attempt
        elif body.get("fit_id") == call.get("args", {}).get("fit_id") and body.get("verdict"):
            attempt = fits.get(body.get("fit_id"))
            if attempt is not None:
                attempt.validation = body
                attempt.validation_call = call
                attempt.validation_indexes = (request_index, index)
    return attempts


def exact_summary(fit: dict, validation: dict | None) -> dict:
    receipt = validation or {}
    return {
        "fit_ok": fit.get("fit_ok"), "fit_error": fit.get("error"),
        "failure_code": fit.get("error_code") or receipt.get("error_code"),
        "k_window": fit.get("k_window"), "r_window": fit.get("r_window"),
        "kweight": fit.get("kweight"), "rfactor": fit.get("fit_statistics", {}).get("r_factor"),
        "verdict": receipt.get("verdict"), "hard_failures": receipt.get("hard_failures", []),
        "quantity_supported": receipt.get("quantity_eligibility", {}).get("all_supported"),
    }


@dataclass(frozen=True)
class FileRef:
    path: str
    sha256: str
    bytes: int
    mtime_ns: int

    @classmethod
    def pin(cls, path, expected=None):
        target = Path(path).resolve(strict=True)
        before = target.stat()
        checksum = file_digest(target)
        after = target.stat()
        if ((before.st_size, before.st_mtime_ns) != (after.st_size, after.st_mtime_ns)
                or (expected is not None and checksum != expected)):
            raise ValueError("Evidence file changed or failed its digest")
        return cls(str(target), checksum, after.st_size, after.st_mtime_ns)

    def current(self) -> bool:
        try:
            stat = Path(self.path).stat()
        except OSError:
            return False
        return (stat.st_size, stat.st_mtime_ns) == (self.bytes, self.mtime_ns)

    def read(self) -> dict:
        raw = Path(self.path).read_bytes()
        if sha256(raw).hexdigest() != self.sha256:
            raise ValueError("Evidence digest does not match the approved record")
        return json.loads(raw)


@dataclass(frozen=True)
class EvidenceRef:
    run_id: str
    fit_id: str
    fit: FileRef
    validation: FileRef | None
    trace: FileRef
    spectrum: dict

    @classmethod
    def from_dict(cls, row):
        return cls(row["run_id"], row["fit_id"], FileRef(**row["fit"]),
                   FileRef(**row["validation"]) if row["validation"] else None,
                   FileRef(**row["trace"]), row["spectrum"])

    def as_dict(self):
        return asdict(self)

    def files(self):
        return (self.fit, self.trace, self.validation) if self.validation else (self.fit, self.trace)

    def read(self):
        result = self.trace.read()
        fit = self.fit.read()
        validation = self.validation.read() if self.validation else None
        attempt = next((a for a in attempts_from_trace(result["tool_trace"]) if a.fit_id == self.fit_id), None)
        if (attempt is None or result["run_id"] != self.run_id
                or fit.get("run_id") != self.run_id or fit.get("fit_id") != self.fit_id):
            raise ValueError("Archive run, tool receipt and native fit identities differ")
        if fit.get("input_provenance", {}).get("exafs_sha256",
                result["input_provenance"]["exafs_sha256"]) != self.spectrum["bytes"]:
            raise ValueError("Archive result is bound to a different spectrum")
        if validation is not None:
            trace_validation = {k: v for k, v in (attempt.validation or {}).items() if k != "validation_file"}
            if validation != trace_validation or validation.get("fit_id") != self.fit_id:
                raise ValueError("Native validation and original validation tool response differ")
        if exact_summary(fit, validation) != exact_summary(attempt.fit, attempt.validation):
            raise ValueError("Fit observation and native numbers do not agree")
        return attempt, fit, validation


def pin_attempt(result_path: Path, fit_id: str) -> EvidenceRef:
    trace = FileRef.pin(result_path)
    result = trace.read()
    attempt = next((a for a in attempts_from_trace(result["tool_trace"]) if a.fit_id == fit_id), None)
    if attempt is None:
        raise KeyError(fit_id)
    observed = attempt.fit
    validation = (attempt.validation or {}).get("validation_file")
    fit_file = FileRef.pin(observed["full_fit_file"], observed["full_fit_sha256"])
    fit = fit_file.read()
    provenance = result["input_provenance"]
    axes = {key: provenance[key] for key in ("data_kind", "energy_unit", "axis_policy") if key in provenance}
    identity = spectrum_identity(provenance["exafs_path"], fit.get("fit_inputs") or attempt.fit_call["args"], axes)
    if identity["bytes"] != provenance["exafs_sha256"]:
        raise ValueError("Original spectrum identity changed")
    ref = EvidenceRef(result["run_id"], fit_id, fit_file, FileRef.pin(validation) if validation else None,
                      trace, identity)
    ref.read()
    return ref


def summary_md(attempt: Attempt, run_id: str, previous: Attempt | None) -> str:
    settings = attempt.settings()
    prev = previous.settings() if previous else {}
    changes = {k: [prev.get(k), settings.get(k)] for k in CHANGE_KEYS
               if prev.get(k) != settings.get(k) or (previous is None and k in settings)}
    return (
        f"# {attempt.number} summary\n"
        f"Run {run_id}, fit {attempt.fit_id or 'no fit_id returned'}\n"
        f"Effective settings {json_text(settings)}\n"
        f"Changes from {previous.number if previous else 'initial settings'} {json_text(changes)}\n"
        f"Observed outcome {json_text(exact_summary(attempt.fit, attempt.validation))}\n"
        f"Source tool trace positions (request, response), zero-based: fit {attempt.fit_indexes}, "
        f"validation {attempt.validation_indexes}."
    )


def rollout_md(run_id: str, attempt: Attempt, trace_path: str | Path,
               fit: dict | None, validation: dict | None, fit_sha256: str | None) -> str:
    fit = fit or attempt.fit
    validation = validation or attempt.validation
    params = {"params": fit.get("params"), "parameter_errors": fit.get("parameter_errors"),
              "delta_E0_eV": fit.get("delta_E0_eV"), "delta_E0_err": fit.get("delta_E0_err")}
    return (
        f"# Rollout for {run_id} / {attempt.fit_id or attempt.number}\n"
        f"Original calls and responses: {trace_path} -> tool_trace. "
        f"Fit positions {attempt.fit_indexes}, validation positions {attempt.validation_indexes}.\n"
        f"Fit call {json_text(attempt.fit_call)}\n"
        f"Validation call {json_text(attempt.validation_call)}\n"
        f"Native fit JSON: {attempt.fit.get('full_fit_file') or 'unavailable'}\n"
        f"Native fit SHA-256: {fit_sha256 or 'unavailable'}\n"
        f"Native validation JSON: {(attempt.validation or {}).get('validation_file') or 'unavailable'}\n"
        f"Outcome {json_text(exact_summary(fit, validation))}\n"
        f"Parameters and conditional errors {json_text(params)}\n"
        "Further fields in native JSON: shells and quantity_summary; parameter_covariance; "
        "curves.data_k, curves.data_chi, curves.model_k and curves.model_chi when present.\n"
        f"Existing curve exports: {fit.get('fit_data_file') or 'unavailable'}; "
        f"{fit.get('fit_plot') or 'unavailable'}.\n"
        f"Validation warnings {json_text((validation or {}).get('soft_warnings', []))}"
    )
