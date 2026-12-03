"""Import a remote native fit against the current sample's exact input bytes."""
from __future__ import annotations

import copy
import re
import shutil
from pathlib import Path

from .common import read, write, sha
from ..remote.bundles import import_result


def sample_inputs(folder, sample):
    selected = {}
    for role in ("EXAFS", "CIF"):
        matches = [a for a in sample["attachments"] if a["role"] == role]
        if len(matches) != 1:
            raise ValueError("导入拟合需要当前样品各一份EXAFS和CIF主输入")
        attachment = matches[0]
        path = (Path(folder)/attachment["file"]).resolve()
        if not path.is_relative_to(Path(folder).resolve()) or sha(path) != attachment["sha256"]:
            raise ValueError("当前样品主输入散列不一致")
        selected[role] = path
    return selected


def fit_options(fit):
    inputs = fit.get("fit_inputs") or {}
    options = {k:inputs.get(k) for k in ("kmin","kmax","rmin","rmax","kweight","rbkg")}
    for name, keys in (("k_window", ("kmin","kmax")), ("r_window", ("rmin","rmax"))):
        if fit.get(name):
            for key,value in zip(keys,fit[name]):
                options[key] = value
    options.update(model_id=inputs.get("model_id") or fit.get("model_id"), compare_candidates=False)
    options["kweight"] = options["kweight"] if options["kweight"] is not None else 2
    options["rbkg"] = options["rbkg"] if options["rbkg"] is not None else 0.8
    return options


def verify_upload(sample_folder, remote_id):
    from .pipeline import input_hash
    folder = Path(sample_folder)
    sample = read(folder/"record.json")
    paths = sample_inputs(folder, sample)
    target = folder/"remote_fits"/remote_id
    bundle = target/"result_bundle.zip"
    imported = import_result(bundle, target/"verified", paths["EXAFS"], paths["CIF"],
                             sample["sample"]["absorber"], sample["sample"]["edge"])
    if imported["state"] != "imported":
        raise ValueError("远端L1未采纳有效拟合或未通过本地科学判据；原始结果已保留")
    manifest = imported["bundle"]
    identity = manifest["metadata"]["model_identity"]
    view = dict(id=remote_id, result_bundle_id=manifest["bundle_id"],
        input_bundle_id=manifest["metadata"]["input_bundle_id"], source_arm=identity.get("arm"),
        fit_id=imported["fit"]["fit_id"], fit_verdict=imported["fit"]["validation"]["verdict"],
        options=fit_options(imported["fit"]), input_hash=input_hash(sample),
        result_zip_sha256=sha(bundle), verification="input hashes and local gate; optimization not replayed")
    write(target/"receipt.json", view)
    return view


def prepare(sample_folder, remote_id, options):
    from .pipeline import input_hash
    if not re.fullmatch(r"remote_[a-f0-9]{16}", remote_id):
        raise ValueError("无效的远端拟合编号")
    folder = Path(sample_folder)
    sample = read(folder/"record.json")
    receipt = read(folder/"remote_fits"/remote_id/"receipt.json")
    bundle = folder/"remote_fits"/remote_id/"result_bundle.zip"
    sample_inputs(folder, sample)
    if receipt["input_hash"] != input_hash(sample) or receipt["result_zip_sha256"] != sha(bundle):
        raise ValueError("样品资料或导入结果已变化，请重新核验远端拟合")
    if options != receipt["options"]:
        raise ValueError("导入拟合须保留其原有模型和窗口设置；调整设置需要新的拟合作业")
    return dict(receipt=receipt, bundle=bundle)


def copy_into_run(folder, snapshot, source):
    paths = sample_inputs(folder, snapshot)
    package = source["bundle"]
    shutil.copy2(package,Path(folder)/"remote_result_bundle.zip")
    imported = import_result(package, Path(folder)/"remote_import", paths["EXAFS"], paths["CIF"],
        snapshot["sample"]["absorber"], snapshot["sample"]["edge"],
        expected_input_id=source["receipt"]["input_bundle_id"])
    if imported["state"] != "imported":
        raise ValueError("远端结果在运行快照中重新核验失败")
    fit = imported["fit"]
    full = read(fit["full_fit_file"])
    full.update(fit)
    native = copy.deepcopy(imported["native_result"])
    native.update(exafs_fit_data=fit, fit_verdict=fit["validation"]["verdict"],
        selected_fit_id=fit["fit_id"],
        source_native_result="remote_import/remote/result.json")
    native["stage_status"]["L1"] = dict(state="ok", method="verified_remote_import",
        source_arm=source["receipt"]["source_arm"], new_local_fit_calls=0, new_local_L1_calls=0)
    write(Path(folder)/"L1_result.json", native)
    write(Path(folder)/"fit.json", full)
    write(Path(folder)/"remote_import_receipt.json", source["receipt"])
    return fit
