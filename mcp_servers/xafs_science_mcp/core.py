"""Transport-independent implementation of the XAFS science MCP tools.

The existing scientific core remains authoritative.  This module adds a
stable, auditable envelope and filesystem receipts; it never asks an LLM to
calculate a scientific value.
"""
from __future__ import annotations

import copy
import hashlib
import json
import math
import os
import re
import shutil
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable
from uuid import uuid4

from xafs_agent.operations.common import atomic_json, digest
from xafs_agent.science import VERSION as SCIENCE_VERSION
from xafs_agent.science import service as science_service
from xafs_agent.science.gate import n_independent, remember_fit, validate_scientific
from xafs_agent.science.reader import read_xas_group


ENVELOPE_VERSION = "xafs-science-mcp-result-v1"
SERVER_VERSION = "1.6.0"
RUN_ID = re.compile(r"[A-Za-z0-9_-]{1,80}")


def _utc_now() -> str:
    return datetime.now(timezone.utc).isoformat()


def _canonical(value: Any) -> bytes:
    return json.dumps(value, sort_keys=True, ensure_ascii=False,
                      allow_nan=False, default=str).encode("utf-8")


def _clean_options(value: dict[str, Any] | None) -> dict[str, Any]:
    if value is None:
        return {}
    if not isinstance(value, dict):
        raise TypeError("options must be a JSON object")
    # Round-trip rejects non-JSON values and NaN/Infinity.
    return json.loads(json.dumps(value, sort_keys=True, ensure_ascii=False, allow_nan=False))


def _load_json_object(path: str | Path) -> dict[str, Any]:
    value = json.loads(Path(path).read_text(encoding="utf-8-sig"))
    if not isinstance(value, dict):
        raise ValueError("JSON input must be an object")
    return value


def _finite(value: Any) -> bool:
    return isinstance(value, (int, float)) and not isinstance(value, bool) and math.isfinite(value)


class ScientificOperationError(Exception):
    """Keep recoverable scientific failures intact across the transport."""
    def __init__(self, payload):
        self.payload = copy.deepcopy(payload)
        super().__init__(str(payload.get("error", "Scientific operation failed")))


def comparison_key(fit):
    """Only known identities and the same observed-data transform can be ranked."""
    provenance = fit.get("input_provenance") or {}
    for name in ("exafs_sha256", "cif_sha256"):
        value = provenance.get(name)
        if not isinstance(value, str) or not re.fullmatch(r"[0-9a-f]{64}", value):
            raise ValueError("Missing or invalid input identity: " + name)
    if fit.get("fit_protocol") not in {"scientific-ss", "scientific-ss-ms"}:
        raise ValueError("Unknown scientific protocol")
    for name in ("absorber", "edge"):
        if not isinstance(fit.get(name), str) or not fit[name].strip():
            raise ValueError("Unknown observed-data identity: " + name)
    for name in ("k_window", "r_window"):
        window = fit.get(name)
        if (not isinstance(window, (list, tuple)) or len(window) != 2
                or not all(_finite(x) and not isinstance(x, bool) for x in window)
                or not 0 <= window[0] < window[1]):
            raise ValueError("Unknown or invalid observed-data window: " + name)
    if type(fit.get("kweight")) is not int or fit["kweight"] not in {0, 1, 2, 3}:
        raise ValueError("Unknown k weighting")
    for name in ("rbkg", "energy_col", "mu_col", "mu_mode"):
        if name not in provenance:
            raise ValueError("Unknown preprocessing: " + name)
    model = fit.get("scientific_model") or {}
    preprocessing_names = (
        "data_kind", "energy_unit", "axis_policy", "edge_step_scale", "e0",
        "pre1", "pre2", "norm1", "norm2", "norm_order")
    if any(name not in model for name in preprocessing_names):
        raise ValueError("Unknown preprocessing configuration")
    preprocessing = {name: model[name] for name in preprocessing_names}
    preprocessing.update({name: provenance[name] for name in (
        "rbkg", "energy_col", "mu_col", "mu_mode")})
    # Raw-count processing must identify both count columns too.
    if provenance["mu_mode"] != "direct":
        for name in ("i0_col", "it_col"):
            if name not in provenance:
                raise ValueError("Unknown count column: " + name)
            preprocessing[name] = provenance[name]
    return _canonical({"spectrum": provenance["exafs_sha256"],
        "cif": provenance["cif_sha256"], "absorber": fit.get("absorber"),
        "edge": fit.get("edge"), "k": fit.get("k_window"),
        "r": fit.get("r_window"), "kweight": fit.get("kweight"),
        "preprocessing": preprocessing})


class ScienceMCP:
    """Deterministic services used by the MCP transport and local tests."""

    def __init__(self, artifact_root: str | Path | None = None):
        configured = artifact_root or os.environ.get("XAFS_SCIENCE_MCP_ARTIFACT_ROOT")
        self.artifact_root = Path(configured or "~/.xafs_agent/mcp_runs").expanduser().resolve()

    def _run_id(self, supplied: str | None) -> str:
        if supplied:
            if not RUN_ID.fullmatch(supplied):
                raise ValueError("run_id must match [A-Za-z0-9_-]{1,80}")
            return supplied
        stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
        return f"mcp_{stamp}_{uuid4().hex[:10]}"

    def _paths(self, run_id: str, trace_id: str) -> Path:
        target = self.artifact_root / "runs" / run_id / "tools" / trace_id
        target.mkdir(parents=True, exist_ok=False)
        return target

    def _provenance(self, paths: dict[str, str | Path | None]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        for key, raw in paths.items():
            if not raw:
                continue
            path = Path(raw).expanduser().resolve()
            if not path.is_file():
                raise FileNotFoundError(path)
            out[key] = {"path": str(path), "bytes": path.stat().st_size, "sha256": digest(path)}
        return out

    def _invoke(
        self,
        tool: str,
        request: dict[str, Any],
        operation: Callable[[str, str, Path], tuple[str, Any, list[str]]],
        *,
        run_id: str | None = None,
        files: dict[str, str | Path | None] | None = None,
    ) -> dict[str, Any]:
        run_id_error: Exception | None = None
        try:
            rid = self._run_id(run_id)
        except Exception as exc:
            # A caller-controlled run id must not tear down the MCP request.
            # Persist the failure under a safe generated id instead.
            rid = self._run_id(None)
            run_id_error = exc
            request = {**request, "requested_run_id": str(run_id)}
        # A request fingerprint is a content identity; an invocation is an event.
        # Repeated or concurrent events always get immutable, distinct receipts.
        trace_id = "trace_" + uuid4().hex
        directory = self._paths(rid, trace_id)
        started = _utc_now()
        provenance: dict[str, Any] = {}
        try:
            if run_id_error is not None:
                raise run_id_error
            provenance = self._provenance(files or {})
            status, result, warnings = operation(rid, trace_id, directory)
            errors: list[dict[str, Any]] = []
        except ScientificOperationError as exc:
            status, result, warnings = "error", exc.payload, []
            errors = [{"code": result.get("error_code", "scientific_failure"),
                "message": str(exc), "retryable": bool(result.get('retryable',bool(result.get("retry_hints")))),
                "stage": result.get('stage',tool)}]
        except Exception as exc:  # MCP failures are data, never protocol-breaking tracebacks.
            status, result, warnings = "error", None, []
            errors = [{
                "code": type(exc).__name__,
                "message": str(exc),
                "retryable": isinstance(exc, (TimeoutError, OSError)) and not isinstance(exc, FileNotFoundError),
                "stage": tool,
            }]
        envelope = {
            "schema_version": ENVELOPE_VERSION,
            "server_version": SERVER_VERSION,
            "scientific_core_version": SCIENCE_VERSION,
            "tool": tool,
            "status": status,
            "run_id": rid,
            "trace_id": trace_id,
            "invocation_id": trace_id,
            "request_fingerprint": hashlib.sha256(_canonical({
                "tool": tool, "request": request, "input_provenance": provenance,
                "requested_files": {k: str(v) for k, v in (files or {}).items() if v},
            })).hexdigest(),
            "created_at": started,
            "input_provenance": provenance,
            "run_config": request,
            "result": result,
            "warnings": warnings,
            "errors": errors,
        }
        atomic_json(directory / "request.json", request)
        atomic_json(directory / "response.json", envelope)
        envelope["receipt"] = {
            "directory": str(directory),
            "request_sha256": digest(directory / "request.json"),
            "response_sha256": digest(directory / "response.json"),
        }
        # Re-write once so the on-disk response carries its own receipt paths;
        # response_sha256 deliberately identifies the immutable pre-receipt body.
        atomic_json(directory / "response_with_receipt.json", envelope)
        return envelope

    def invalid_request(self, tool: str, request: dict[str, Any], error: Exception,
                        *, run_id: str | None = None) -> dict[str, Any]:
        """Return a normal error envelope for transport-level argument parsing."""
        def operation(_rid: str, _trace: str, _directory: Path):
            raise ValueError(str(error))
        return self._invoke(tool, request, operation, run_id=run_id)

    def inspect_spectrum(
        self,
        exafs_path: str,
        *,
        data_kind: str = "auto",
        energy_unit: str = "auto",
        axis_policy: str = "strict",
        energy_col: int = 0,
        mu_col: int = -1,
        mu_mode: str = "direct",
        i0_col: int = 1,
        it_col: int = 2,
        run_id: str | None = None,
    ) -> dict[str, Any]:
        request = dict(data_kind=data_kind, energy_unit=energy_unit, axis_policy=axis_policy,
                       energy_col=energy_col, mu_col=mu_col, mu_mode=mu_mode,
                       i0_col=i0_col, it_col=it_col)

        def operation(_rid: str, _trace: str, _directory: Path):
            group, kind = read_xas_group(exafs_path, energy_col=energy_col, mu_col=mu_col,
                mu_mode=mu_mode, i0_col=i0_col, it_col=it_col, data_kind=data_kind,
                energy_unit=energy_unit, axis_policy=axis_policy)
            axis = group.energy if kind == "mu" else group.k
            signal = group.mu if kind == "mu" else group.chi
            result = {
                "data_kind": kind,
                "points": int(len(axis)),
                "axis_min": float(axis.min()),
                "axis_max": float(axis.max()),
                "signal_min": float(signal.min()),
                "signal_max": float(signal.max()),
                "axis_strictly_increasing": bool((axis[1:] > axis[:-1]).all()),
                "all_finite": bool(math.isfinite(float(axis.min())) and math.isfinite(float(signal.min()))),
                "read_provenance": group.read_provenance,
            }
            return "ok", result, []

        return self._invoke("inspect_spectrum", request, operation, run_id=run_id,
                            files={"exafs": exafs_path})

    def calculate_nind(self, kmin: float, kmax: float, rmin: float, rmax: float,
                       *, n_variables: int = 0, run_id: str | None = None) -> dict[str, Any]:
        request = dict(kmin=kmin, kmax=kmax, rmin=rmin, rmax=rmax, n_variables=n_variables)

        def operation(_rid: str, _trace: str, _directory: Path):
            values = (kmin, kmax, rmin, rmax)
            if not all(_finite(v) for v in values) or kmax <= kmin or rmax <= rmin or rmin < 0:
                raise ValueError("finite ordered k/R windows are required")
            if isinstance(n_variables, bool) or not isinstance(n_variables, int) or n_variables < 0:
                raise ValueError("n_variables must be a non-negative integer")
            nind = n_independent(kmin, kmax, rmin, rmax)
            margin = nind - n_variables if n_variables else None
            result = {
                "n_independent": nind,
                "n_variables": n_variables,
                "margin": margin,
                "sufficient": None if not n_variables else nind > n_variables,
                "formula": "1 + 2*(kmax-kmin)*(rmax-rmin)/pi",
                "warning": "Necessary information bound only; it does not prove parameter identifiability.",
            }
            return "ok", result, [result["warning"]]

        return self._invoke("calculate_nind", request, operation, run_id=run_id)

    def generate_feff_paths(self, cif_path: str, absorber: str, *, edge: str = "K",
                            r_max: float = 4.0, protocol: str = "scientific-ss",
                            options: dict[str, Any] | None = None,
                            model_id: str | None = None,
                            run_id: str | None = None) -> dict[str, Any]:
        opts = _clean_options(options)
        request = dict(absorber=absorber, edge=edge, r_max=r_max,
                       protocol=protocol, options=opts, model_id=model_id)

        def operation(_rid: str, _trace: str, directory: Path):
            result = science_service.list_paths(
                {"cif_path": cif_path, "absorber": absorber, "edge": edge, "r_max": r_max, "model_id": model_id},
                config=opts, protocol=protocol)
            atomic_json(directory / "paths.json", result)
            return "ok", result, [result["note"]]

        return self._invoke("generate_feff_paths", request, operation, run_id=run_id,
                            files={"cif": cif_path})

    def run_fit(self, exafs_path: str, cif_path: str, absorber: str, *, edge: str = "K",
                kmin: float = 2.0, kmax: float = 12.0, rmin: float = 1.0,
                rmax: float = 3.0, kweight: int = 2, rbkg: float = 0.8,
                data_kind: str = "auto", energy_unit: str = "auto",
                axis_policy: str = "strict", energy_col: int = 0, mu_col: int = -1,
                mu_mode: str = "direct", i0_col: int = 1, it_col: int = 2,
                protocol: str = "scientific-ss",
                options: dict[str, Any] | None = None,
                model_id: str | None = None,
                requested_quantities: list[str] | None = None,
                run_id: str | None = None) -> dict[str, Any]:
        opts = _clean_options(options)
        request = dict(absorber=absorber, edge=edge, kmin=kmin, kmax=kmax,
            rmin=rmin, rmax=rmax, kweight=kweight, rbkg=rbkg,
            data_kind=data_kind, energy_unit=energy_unit, axis_policy=axis_policy,
            energy_col=energy_col, mu_col=mu_col, mu_mode=mu_mode,
            i0_col=i0_col, it_col=it_col, protocol=protocol, options=opts, model_id=model_id)
        requested = requested_quantities if requested_quantities is not None else opts.get('requested_quantities', ['bond_length'])
        request['requested_quantities'] = requested
        arguments = dict(exafs_path=exafs_path, cif_path=cif_path, absorber=absorber,
            edge=edge, kmin=kmin, kmax=kmax, rmin=rmin, rmax=rmax,
            kweight=kweight, rbkg=rbkg, energy_col=energy_col, mu_col=mu_col,
            mu_mode=mu_mode, i0_col=i0_col, it_col=it_col, model_id=model_id)
        configured = dict(opts, data_kind=data_kind, energy_unit=energy_unit,
                          axis_policy=axis_policy, requested_quantities=requested)

        def operation(_rid: str, _trace: str, directory: Path):
            from xafs_agent.science.task_contract import build_task_spec
            if requested_quantities is not None and 'requested_quantities' in opts and opts['requested_quantities'] != requested_quantities:
                raise ValueError('conflicting requested quantities in MCP arguments and options')
            task = build_task_spec(requested_quantities=requested, protocol=protocol, fixed_fit_args=arguments)
            fit = science_service.fit(arguments, configured, protocol)
            if not isinstance(fit, dict):
                raise TypeError("scientific core returned a non-object")
            if fit.get("error"):
                atomic_json(directory / "failed_attempt.json", fit)
                raise ScientificOperationError(fit)
            if fit.get("schema_version") != "xafs-fit-v4":
                raise ValueError("scientific core did not return xafs-fit-v4")
            if fit.get('calibration_workflow'):
                from xafs_agent.science.standard_calibration import archive_evidence
                archive_evidence(fit,directory)
            fit_id = remember_fit(fit)
            fit["fit_id"] = fit_id
            validation = validate_scientific(fit)
            validation["fit_id"] = fit_id
            fit["validation"] = copy.deepcopy(validation)
            fit['task_contract'] = task.model_dump()
            full_path = directory / "full_fit.json"
            atomic_json(full_path, fit)
            atomic_json(directory / "validation.json", validation)
            observation = science_service.observation(fit)
            observation["full_fit_file"] = str(full_path)
            observation["full_fit_sha256"] = digest(full_path)
            status = "rejected" if validation.get("verdict") == "reject" else "ok"
            warnings = list(validation.get("soft_warnings") or [])
            return status, {"fit": observation, "validation": validation,
                            "task_contract": task.model_dump()}, warnings

        return self._invoke("run_fit", request, operation, run_id=run_id,
                            files={"exafs": exafs_path, "cif": cif_path})

    def validate_fit(self, *, fit_path: str | None = None,
                     fit: dict[str, Any] | None = None,
                     exafs_path: str | None = None, cif_path: str | None = None,
                     run_id: str | None = None) -> dict[str, Any]:
        request = {"fit_source": "path" if fit_path else "object",
                   "verify_exafs": bool(exafs_path), "verify_cif": bool(cif_path)}
        files = {"fit": fit_path, "exafs": exafs_path, "cif": cif_path}

        def operation(_rid: str, _trace: str, directory: Path):
            if bool(fit_path) == bool(fit is not None):
                raise ValueError("provide exactly one of fit_path or fit")
            value = _load_json_object(fit_path) if fit_path else copy.deepcopy(fit)
            if value.get("schema_version") != "xafs-fit-v4":
                raise ValueError("validate_fit requires xafs-fit-v4")
            identity: dict[str, Any] = {}
            provenance = value.get("input_provenance") or {}
            for label, path, field in (("exafs", exafs_path, "exafs_sha256"),
                                       ("cif", cif_path, "cif_sha256")):
                if path:
                    actual = digest(Path(path).expanduser().resolve())
                    expected = provenance.get(field)
                    identity[label] = {"expected": expected, "actual": actual,
                                       "match": bool(expected and expected == actual)}
                    if not identity[label]["match"]:
                        raise ValueError(f"{label} input hash does not match fit provenance")
            validation = validate_scientific(value)
            fit_id = value.get("fit_id") or remember_fit(value)
            validation["fit_id"] = fit_id
            result = {"fit_id": fit_id, "validation": validation,
                      "input_identity": identity,
                      "uncertainty": value.get("parameter_diagnostics") or {
                          "parameter_errors": value.get("parameter_errors"),
                          "parameter_covariance": value.get("parameter_covariance")}}
            atomic_json(directory / "fit_audit.json", result)
            status = "rejected" if validation.get("verdict") == "reject" else "ok"
            return status, result, list(validation.get("soft_warnings") or [])

        return self._invoke("validate_fit", request, operation, run_id=run_id, files=files)

    def compare_fits(self, fit_paths: list[str], *, requested_quantities: list[str] | None = None, run_id: str | None = None) -> dict[str, Any]:
        raw_paths = fit_paths if isinstance(fit_paths, list) else []
        requested = ['bond_length'] if requested_quantities is None else requested_quantities
        request = {"fit_paths": [str(Path(p).expanduser().resolve()) for p in raw_paths], "requested_quantities": requested}

        def operation(_rid: str, _trace: str, directory: Path):
            if not isinstance(fit_paths, list) or len(fit_paths) < 2 or len(fit_paths) > 20:
                raise ValueError("compare_fits requires 2-20 fit JSON paths")
            from xafs_agent.science.quantity_support import assess
            from xafs_agent.science.l1_contract import validate_requested_quantities
            validate_requested_quantities(requested)
            fits = [_load_json_object(p) for p in raw_paths]
            if any(f.get("schema_version") != "xafs-fit-v4" for f in fits):
                raise ValueError("all candidates must be xafs-fit-v4")
            keys, comparison_errors = [], []
            for value in fits:
                try:
                    keys.append(comparison_key(value))
                except ValueError as exc:
                    comparison_errors.append(str(exc))
            comparable = not comparison_errors and len(set(keys)) == 1
            rows = []
            order = {"good": 0, "acceptable": 1, "caveat": 2, "reject": 3}
            for path, value in zip(raw_paths, fits):
                gate = validate_scientific(value)
                rows.append({"path": str(Path(path).resolve()),
                             "fit_id": value.get("fit_id") or remember_fit(value),
                             "verdict": gate.get("verdict"),
                             "hard_failures": gate.get("hard_failures") or [],
                             "soft_warnings": gate.get("soft_warnings") or [],
                             "r_factor": (value.get("fit_statistics") or {}).get("r_factor"),
                             "n_variables": (value.get("fit_statistics") or {}).get("n_variables"),
                             "parameter_budget": value.get("parameter_budget")})
                rows[-1]['quantity_support'] = assess(value, gate, requested)
            selected = None
            eligible = [row for row in rows if row["verdict"] in {"good", "acceptable", "caveat"} and row['quantity_support']['all_supported']]
            if comparable and eligible:
                selected = min(eligible, key=lambda row: (
                    order.get(row["verdict"], 9),
                    row["r_factor"] if _finite(row["r_factor"]) else float("inf"),
                    row["n_variables"] if isinstance(row["n_variables"], int) else 10**9,
                ))["fit_id"]
            result = {"comparable": comparable,
                      "comparability_reason": "same input identities, absorber/edge, windows, kweight and preprocessing" if comparable
                      else "; ".join(comparison_errors) or "candidates differ in input or data-transform conditions",
                      "selection_policy": "requested-quantity support, then gate verdict, R-factor and model size; only for comparable candidates; conditional support is not accuracy",
                      "requested_quantities": requested,
                      "selected_fit_id": selected, "candidates": rows}
            atomic_json(directory / "comparison.json", result)
            return ("not_comparable" if not comparable else "ok" if selected else "unresolved" if any(r['verdict']!='reject' for r in rows) else "rejected"), result, []

        files = {f"fit_{i+1}": path for i, path in enumerate(raw_paths)}
        return self._invoke("compare_fits", request, operation, run_id=run_id, files=files)

    def export_evidence_bundle(self, fit_path: str, output_dir: str, *,
                               audit_path: str | None = None, include_inputs: bool = True,
                               run_id: str | None = None) -> dict[str, Any]:
        request = {"include_inputs": include_inputs, "has_audit": bool(audit_path),
                   "output_dir": str(Path(output_dir).expanduser().resolve())}
        files = {"fit": fit_path, "audit": audit_path}

        def operation(rid: str, trace_id: str, directory: Path):
            fit = _load_json_object(fit_path)
            if fit.get("schema_version") != "xafs-fit-v4":
                raise ValueError("evidence export requires xafs-fit-v4")
            gate = validate_scientific(fit)
            root = Path(output_dir).expanduser().resolve()
            root.mkdir(parents=True, exist_ok=True)
            fit_id = fit.get("fit_id") or remember_fit(fit)
            destination = root / f"{fit_id}_{digest(fit_path)[:8]}"
            if destination.exists():
                raise FileExistsError(f"refusing to overwrite evidence bundle: {destination}")
            stage = root / (".stage_" + uuid4().hex)
            stage.mkdir()
            try:
                shutil.copy2(fit_path, stage / "full_fit.json")
                atomic_json(stage / "validation.json", gate)
                if audit_path:
                    shutil.copy2(audit_path, stage / "fit_audit.json")
                copied_inputs = []
                if include_inputs:
                    for key in ("exafs_path", "cif_path"):
                        source = (fit.get("input_provenance") or {}).get(key)
                        if source and Path(source).is_file():
                            target = stage / "inputs" / (key + Path(source).suffix)
                            target.parent.mkdir(parents=True, exist_ok=True)
                            shutil.copy2(source, target)
                            copied_inputs.append(target.relative_to(stage).as_posix())
                workflow=fit.get('calibration_workflow') or {}
                if workflow:
                    # Export the already audited, immutable copies beside the
                    # sample. Never recursively copy an arbitrary source dir.
                    standard_path=Path(workflow['archived_standard_fit_file']).resolve()
                    audit_file=Path(workflow['archived_standard_validation_file']).resolve()
                    if digest(standard_path)!=workflow['standard_fit_sha256'] or digest(audit_file)!=workflow['standard_validation_sha256']:
                        raise ValueError('Calibration export source differs from the bound foil receipt')
                    target=stage/'calibration_standard';target.mkdir()
                    shutil.copy2(standard_path,target/'fit.json')
                    shutil.copy2(audit_file,target/'validation.json')
                    foil=_load_json_object(standard_path)
                    mapping=_load_json_object(standard_path.parent/'archive_mapping.json')
                    if mapping['standard_fit_sha256']!=workflow['standard_fit_sha256'] or mapping['standard_validation_sha256']!=workflow['standard_validation_sha256']:
                        raise ValueError('Calibration export mapping is bound to another standard')
                    expected={r['path_sha256'] for r in foil.get('path_inventory',[])}
                    expected.update(a['input_sha256'] for r in (foil.get('structure') or {}).get('feff_generations',[]) for a in r.get('attempts',[]))
                    expected.update((foil.get('input_provenance') or {}).get(k) for k in ('exafs_sha256','cif_sha256'))
                    exported=[]
                    for entry in mapping.get('feff_files',{}).values():
                        source=Path(entry['path']).resolve()
                        relative=source.relative_to(standard_path.parent)
                        if not include_inputs and relative.parts[0]=='inputs':continue
                        if entry['sha256'] not in expected or digest(source)!=entry['sha256']:
                            raise ValueError('Calibration export artifact identity mismatch')
                        calibration_file=target/relative
                        calibration_file.parent.mkdir(parents=True,exist_ok=True)
                        shutil.copy2(source,calibration_file)
                        exported.append(dict(path=relative.as_posix(),sha256=digest(calibration_file)))
                    atomic_json(target/'export_mapping.json',dict(standard_fit_sha256=workflow['standard_fit_sha256'],
                        standard_validation_sha256=workflow['standard_validation_sha256'],files=exported))
                entries = []
                for path in sorted(stage.rglob("*")):
                    if path.is_file():
                        entries.append({"path": path.relative_to(stage).as_posix(),
                                        "bytes": path.stat().st_size, "sha256": digest(path)})
                manifest = {"schema_version": "xafs-science-evidence-v1", "run_id": rid,
                            "trace_id": trace_id, "fit_id": fit_id,
                            "scientific_core_version": SCIENCE_VERSION,
                            "validation_verdict": gate.get("verdict"),
                            "copied_inputs": copied_inputs, "files": entries}
                atomic_json(stage / "manifest.json", manifest)
                stage.rename(destination)
            finally:
                if stage.exists() and stage.parent == root and stage.name.startswith(".stage_"):
                    shutil.rmtree(stage)
            result = {"bundle": str(destination),
                      "manifest": str(destination / "manifest.json"),
                      "manifest_sha256": digest(destination / "manifest.json"),
                      "fit_id": fit_id, "validation": gate}
            atomic_json(directory / "export_receipt.json", result)
            status = "rejected" if gate.get("verdict") == "reject" else "ok"
            return status, result, list(gate.get("soft_warnings") or [])

        return self._invoke("export_evidence_bundle", request, operation,
                            run_id=run_id, files=files)
