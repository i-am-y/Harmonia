"""Hash-verified portable inputs/results; extraction never trusts remote paths."""
from __future__ import annotations

import hashlib
import json
import os
import shutil
import stat
from pathlib import Path, PurePosixPath
import uuid
import zipfile

INPUT_VERSION = "xafs-remote-l1-input-v1"
RESULT_VERSION = "xafs-remote-l1-result-v1"
MANIFEST = "bundle.json"


def sha(path):
    digest = hashlib.sha256()
    with Path(path).open("rb") as stream:
        for chunk in iter(lambda: stream.read(4*1024*1024), b""):
            digest.update(chunk)
    return digest.hexdigest()


def canonical(value):
    return json.dumps(value, ensure_ascii=False, sort_keys=True, separators=(",", ":"),
                      allow_nan=False).encode("utf-8")


def member_path(name):
    if not isinstance(name, str) or not name or "\\" in name or ":" in name or "\0" in name:
        raise ValueError("Invalid portable bundle member")
    path = PurePosixPath(name)
    if path.is_absolute() or any(p in {"", ".", ".."} for p in name.split("/")):
        raise ValueError("Bundle member escapes its root")
    return path


def write_bundle(destination, schema, metadata, files):
    destination = Path(destination)
    if schema not in {INPUT_VERSION, RESULT_VERSION}:
        raise ValueError("Unknown remote bundle schema")
    entries = []
    for name, source in sorted(files.items()):
        member_path(name)
        source = Path(source)
        if name == MANIFEST or not source.is_file() or source.is_symlink():
            raise ValueError("Bundle source must be a regular payload file")
        entries.append(dict(path=name, bytes=source.stat().st_size, sha256=sha(source)))
    manifest = dict(schema_version=schema, metadata=metadata, files=entries)
    manifest["bundle_id"] = hashlib.sha256(canonical(manifest)).hexdigest()
    destination.parent.mkdir(parents=True, exist_ok=True)
    with destination.open("xb") as output:
        with zipfile.ZipFile(output, "w", compression=zipfile.ZIP_DEFLATED, compresslevel=1) as archive:
            for entry in entries:
                archive.write(files[entry["path"]], entry["path"])
            archive.writestr(MANIFEST, canonical(manifest))
    return manifest


def validate_manifest(manifest):
    if not isinstance(manifest, dict) or manifest.get("schema_version") not in {INPUT_VERSION, RESULT_VERSION}:
        raise ValueError("Unsupported remote bundle")
    identity = dict(manifest)
    actual = identity.pop("bundle_id", None)
    if actual != hashlib.sha256(canonical(identity)).hexdigest():
        raise ValueError("Bundle manifest identity mismatch")
    names = set()
    for entry in manifest["files"]:
        name = entry["path"]
        member_path(name)
        if name == MANIFEST or name in names or not isinstance(entry["bytes"], int) or entry["bytes"] < 0:
            raise ValueError("Invalid/duplicate bundle entry")
        if not isinstance(entry["sha256"], str) or len(entry["sha256"]) != 64:
            raise ValueError("Invalid payload SHA256")
        names.add(name)
    return manifest


def verify_directory(root):
    root = Path(root)
    manifest = validate_manifest(json.loads((root/MANIFEST).read_text(encoding="utf-8")))
    expected = {entry["path"] for entry in manifest["files"]} | {MANIFEST}
    actual = {p.relative_to(root).as_posix() for p in root.rglob("*") if p.is_file()}
    if actual != expected:
        raise ValueError("Extracted bundle has missing or extra files")
    for entry in manifest["files"]:
        path = root/entry["path"]
        if path.is_symlink() or path.stat().st_size != entry["bytes"] or sha(path) != entry["sha256"]:
            raise ValueError("Extracted payload mismatch: "+entry["path"])
    return manifest


def extract_bundle(source, destination, *, max_bytes=8*1024**3, max_members=30000):
    """Validate every byte and name before atomically publishing a new directory."""
    source, destination = Path(source), Path(destination)
    with zipfile.ZipFile(source) as archive:
        infos = archive.infolist()
        names = [i.filename for i in infos]
        if len(names) != len(set(names)) or len(names) > max_members:
            raise ValueError("Duplicate/excessive archive members")
        if MANIFEST not in names or sum(i.file_size for i in infos) > max_bytes:
            raise ValueError("Missing manifest or excessive archive size")
        for item in infos:
            member_path(item.filename)
            if item.is_dir() or stat.S_ISLNK(item.external_attr >> 16):
                raise ValueError("Only regular file members are supported")
        manifest_info = archive.getinfo(MANIFEST)
        if manifest_info.file_size > 32*1024**2:
            raise ValueError("Manifest is too large")
        manifest = validate_manifest(json.loads(archive.read(MANIFEST)))
        expected = {entry["path"] for entry in manifest["files"]} | {MANIFEST}
        if set(names) != expected:
            raise ValueError("Archive contents differ from manifest")
        if destination.exists():
            previous = verify_directory(destination)
            if previous != manifest:
                raise FileExistsError("Existing destination belongs to another bundle")
            return manifest
        destination.parent.mkdir(parents=True, exist_ok=True)
        staging = destination.parent/("."+destination.name+"."+uuid.uuid4().hex+".incoming")
        staging.mkdir()
        try:
            for item in infos:
                path = staging/item.filename
                path.parent.mkdir(parents=True, exist_ok=True)
                with archive.open(item) as src, path.open("xb") as dst:
                    shutil.copyfileobj(src, dst, length=4*1024*1024)
            verify_directory(staging)
            staging.rename(destination)
        finally:
            if staging.exists():
                if not staging.resolve().is_relative_to(destination.parent.resolve()) or staging.resolve() == destination.parent.resolve():
                    raise ValueError("Refusing cleanup outside the requested bundle parent")
                shutil.rmtree(staging)
    return manifest


def create_input(destination, spectrum, cif, task, config, *, provenance=None, assets=None):
    task = dict(task)
    if set(task) & {"exafs_path", "cif_path", "fit_result_path"}:
        raise ValueError("Bundle owns the primary input paths")
    if any("password" in key.lower() or "api_key" in key.lower() for key in config):
        raise ValueError("Credentials and credential configuration are not bundle payload")
    files = {"inputs/spectrum.dat": Path(spectrum), "inputs/structure.cif": Path(cif)}
    for name, path in (assets or {}).items():
        member_path(name)
        files["originals/"+name] = Path(path)
    return write_bundle(destination, INPUT_VERSION,
        dict(task=task, config=config, provenance=provenance or {},
             exafs_member="inputs/spectrum.dat", cif_member="inputs/structure.cif"), files)


def export_result(destination, job, input_manifest, identity):
    job = Path(job)
    result = json.loads((job/"result.json").read_text(encoding="utf-8"))
    files = {"result.json": job/"result.json", "identity.json": job/"identity.json"}
    for name in ("artifacts", "model_calls", "telemetry"):
        folder = job/name
        if folder.exists():
            for path in folder.rglob("*"):
                if path.is_file():
                    files[path.relative_to(job).as_posix()] = path
    # The journal retains exact tool returns even when a terminal error means
    # there is no subsequent model request containing that observation.
    journal = job/"runtime/runs/l1"
    for name in ("journal.sqlite3", "experiment.json", "status.json", "metrics.json",
                 "skill_resolutions.json", "result_receipt.json"):
        path = journal/name
        if path.is_file():
            files[path.relative_to(job).as_posix()] = path
    fit = result.get("exafs_fit_data")
    selected = None
    if fit:
        path = Path(fit["full_fit_file"]).resolve()
        if not path.is_relative_to(job.resolve()) or not path.is_file() or sha(path) != fit["full_fit_sha256"]:
            raise ValueError("Selected full fit is not a verified job artifact")
        selected = path.relative_to(job).as_posix()
        files[selected] = path
    return write_bundle(destination, RESULT_VERSION,
        dict(input_bundle_id=input_manifest["bundle_id"], model_identity=identity,
             selected_fit_member=selected, result_member="result.json",
             L1_status=result.get("stage_status", {}).get("L1"),
             fit_verdict=result.get("fit_verdict")), files)


def import_result(bundle, destination, spectrum, cif, absorber, edge, *, expected_input_id=None):
    """Publish a verified local derivative; frozen remote bytes stay unchanged."""
    from ..imports import load_external_fit
    root = Path(destination)
    manifest = extract_bundle(bundle, root/"remote")
    if manifest["schema_version"] != RESULT_VERSION:
        raise ValueError("Expected result bundle")
    if expected_input_id is not None and manifest["metadata"]["input_bundle_id"] != expected_input_id:
        raise ValueError("Result belongs to another frozen input request")
    selected = manifest["metadata"]["selected_fit_member"]
    native = json.loads((root/"remote"/manifest["metadata"]["result_member"]).read_text(encoding="utf-8"))
    if (native.get("stage_status") or {}).get("L1", {}).get("state") != "ok":
        return dict(state="l1_failed", native_result=native, bundle=manifest, fit=None)
    if selected is None:
        return dict(state="no_adopted_fit", native_result=native, bundle=manifest, fit=None)
    member_path(selected)
    expected = {r["path"] for r in manifest["files"]}
    if selected not in expected:
        raise ValueError("Selected fit is not a declared payload")
    path = root/"remote"/selected
    selected_raw = json.loads(path.read_text(encoding="utf-8"))
    native_fit = native.get("exafs_fit_data") or {}
    if not native_fit or selected_raw.get("fit_id") != native_fit.get("fit_id"):
        raise ValueError("Selected native fit ID differs from the remote adoption")
    if native_fit.get("full_fit_sha256") != sha(path):
        raise ValueError("Selected native fit SHA differs from the remote adoption")
    fit = load_external_fit(path, spectrum, cif, absorber, edge)
    fit["full_fit_sha256"] = sha(path)
    fit["import_provenance"].update(input_bundle_id=manifest["metadata"]["input_bundle_id"],
                                    result_bundle_id=manifest["bundle_id"])
    mapped = {}
    native_root = None
    if native.get("exafs_fit_data"):
        native_root = str(Path(native["exafs_fit_data"]["full_fit_file"]).parent)
    for key in ("fit_plot", "fit_data_file", "fit_trajectory_file"):
        original = (native.get("exafs_fit_data") or {}).get(key)
        if original and native_root:
            candidate = str(PurePosixPath(selected).parent/PurePosixPath(original.replace("\\", "/")).name)
            if candidate in expected:
                mapped[key] = str(root/"remote"/candidate)
    fit.update(mapped)
    state = "imported" if fit["validation"]["verdict"] in {"good", "acceptable", "caveat"} else "scientific_reject"
    return dict(state=state, native_result=native, bundle=manifest, fit=fit)
