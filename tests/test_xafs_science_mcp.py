import asyncio
import copy
import json
from pathlib import Path

import pytest

from mcp_servers.xafs_science_mcp.core import ENVELOPE_VERSION, ScienceMCP
from xafs_agent.operations.common import digest


def _fit(exafs: Path, cif: Path, *, r_factor: float = 0.01,
         r_window=(1.0, 3.0)) -> dict:
    return {
        "schema_version": "xafs-fit-v4",
        "fit_ok": True,
        "fit_protocol": "scientific-ss",
        "scientific_model": {"data_kind": None, "energy_unit": None,
            "axis_policy": None, "edge_step_scale": 1.0, "e0": None,
            "pre1": None, "pre2": None, "norm1": None, "norm2": None,
            "norm_order": None},
        "absorber": "Cu",
        "edge": "K",
        "k_window": [2.0, 12.0],
        "r_window": list(r_window),
        "kweight": 2,
        "amplitude_S02": 0.9,
        "delta_E0_eV": 1.0,
        "fit_statistics": {"r_factor": r_factor, "n_variables": 4},
        "params": {"amp": 0.9, "del_e0": 1., "dr": -0.01, "ss": 0.006},
        "parameter_errors": {"amp": 0.05, "del_e0": 0.2, "dr": 0.01, "ss": 0.001},
        "parameter_covariance": {
            "status": "available", "names": ["amp", "del_e0", "dr", "ss"],
            "matrix": [[0.0025,0,0,0],[0,0.04,0,0],[0,0,0.0001,0],[0,0,0,0.000001]]
        },
        "parameter_diagnostics": {
            "covariance_finite": True,
            "missing_errors": [],
            "strong_correlations": [],
        },
        "shells": [{
            "backscatterer": "Cu",
            "R_eff_crystal": 2.55,
            "bond_length_fit": 2.54,
            "delta_R": -0.01,
            "sigma2": 0.006,
            "crystal_degeneracy": 12.0,
            "coordination_number": 12.0,
            "scattering_type": "single",
            "parameter_expressions": {"deltar": "dr", "sigma2": "ss", "s02": "amp"},
        }],
        "input_provenance": {
            "exafs_path": str(exafs.resolve()),
            "cif_path": str(cif.resolve()),
            "exafs_sha256": digest(exafs),
            "cif_sha256": digest(cif),
            "rbkg": 0.8, "energy_col": 0, "mu_col": -1, "mu_mode": "direct",
        },
    }


def _inputs(tmp_path: Path):
    exafs = tmp_path / "spectrum.dat"
    cif = tmp_path / "structure.cif"
    exafs.write_text("1 2\n2 3\n", encoding="utf-8")
    cif.write_text("data_test\n", encoding="utf-8")
    return exafs, cif


def test_nind_envelope_and_receipt(tmp_path):
    core = ScienceMCP(tmp_path / "artifacts")
    out = core.calculate_nind(2, 12, 1, 3, n_variables=5, run_id="nind_test")

    assert out["schema_version"] == ENVELOPE_VERSION
    assert out["status"] == "ok"
    assert out["result"]["n_independent"] == pytest.approx(13.7323954474)
    assert out["result"]["sufficient"] is True
    receipt = Path(out["receipt"]["directory"])
    assert (receipt / "request.json").is_file()
    assert (receipt / "response.json").is_file()
    assert (receipt / "response_with_receipt.json").is_file()
    assert digest(receipt / "request.json") == out["receipt"]["request_sha256"]


def test_invalid_run_id_is_a_persisted_error(tmp_path):
    core = ScienceMCP(tmp_path / "artifacts")
    out = core.calculate_nind(2, 12, 1, 3, run_id="../escape")

    assert out["status"] == "error"
    assert out["errors"][0]["code"] == "ValueError"
    assert out["run_config"]["requested_run_id"] == "../escape"
    assert Path(out["receipt"]["directory"]).is_relative_to(
        (tmp_path / "artifacts").resolve()
    )


def test_missing_input_is_structured_error(tmp_path):
    core = ScienceMCP(tmp_path / "artifacts")
    out = core.inspect_spectrum(str(tmp_path / "missing.dat"), run_id="missing")

    assert out["status"] == "error"
    assert out["result"] is None
    assert out["errors"][0]["code"] == "FileNotFoundError"
    assert out["errors"][0]["retryable"] is False


def test_run_fit_reuses_core_and_records_uncertainty(monkeypatch, tmp_path):
    exafs, cif = _inputs(tmp_path)
    expected = _fit(exafs, cif)
    seen = {}

    def fake_fit(arguments, config, protocol):
        seen.update(arguments=arguments, config=config, protocol=protocol)
        return copy.deepcopy(expected)

    monkeypatch.setattr(
        "mcp_servers.xafs_science_mcp.core.science_service.fit", fake_fit
    )
    core = ScienceMCP(tmp_path / "artifacts")
    out = core.run_fit(
        str(exafs), str(cif), "Cu", kmin=2, kmax=12, rmin=1, rmax=3,
        i0_col=4, it_col=5,
        run_id="fit_test",
    )

    assert out["status"] == "ok"
    assert seen["protocol"] == "scientific-ss"
    assert seen["arguments"]["i0_col"] == 4 and seen["arguments"]["it_col"] == 5
    assert out["input_provenance"]["exafs"]["sha256"] == digest(exafs)
    result = out["result"]
    assert result["fit"]["parameter_errors"]["amp"] == 0.05
    assert result["validation"]["verdict"] in {"good", "acceptable", "caveat"}
    full_fit = Path(result["fit"]["full_fit_file"])
    assert full_fit.is_file()
    assert digest(full_fit) == result["fit"]["full_fit_sha256"]


def test_validate_fit_checks_input_identity_and_bad_contract(tmp_path):
    exafs, cif = _inputs(tmp_path)
    fit_path = tmp_path / "fit.json"
    fit_path.write_text(json.dumps(_fit(exafs, cif)), encoding="utf-8")
    core = ScienceMCP(tmp_path / "artifacts")

    good = core.validate_fit(
        fit_path=str(fit_path), exafs_path=str(exafs), cif_path=str(cif),
        run_id="audit_good",
    )
    assert good["status"] == "ok"
    assert good["result"]["input_identity"]["exafs"]["match"] is True

    bad = core.validate_fit(run_id="audit_bad")
    assert bad["status"] == "error"
    assert "exactly one" in bad["errors"][0]["message"]


def test_compare_only_ranks_compatible_fits(tmp_path):
    exafs, cif = _inputs(tmp_path)
    first = tmp_path / "first.json"
    second = tmp_path / "second.json"
    third = tmp_path / "third.json"
    first.write_text(json.dumps(_fit(exafs, cif, r_factor=0.02)), encoding="utf-8")
    second.write_text(json.dumps(_fit(exafs, cif, r_factor=0.01)), encoding="utf-8")
    third.write_text(
        json.dumps(_fit(exafs, cif, r_factor=0.005, r_window=(1.2, 3.0))),
        encoding="utf-8",
    )
    core = ScienceMCP(tmp_path / "artifacts")

    ranked = core.compare_fits([str(first), str(second)], run_id="compare_ok")
    assert ranked["status"] == "ok"
    assert ranked["result"]["comparable"] is True
    assert ranked["result"]["selected_fit_id"] == ranked["result"]["candidates"][1]["fit_id"]

    refused = core.compare_fits([str(first), str(third)], run_id="compare_refuse")
    assert refused["status"] == "not_comparable"
    assert refused["result"]["selected_fit_id"] is None

    malformed = core.compare_fits(None, run_id="compare_bad")
    assert malformed["status"] == "error"


def test_evidence_export_hashes_files_and_refuses_overwrite(tmp_path):
    exafs, cif = _inputs(tmp_path)
    fit_path = tmp_path / "fit.json"
    fit_path.write_text(json.dumps(_fit(exafs, cif)), encoding="utf-8")
    core = ScienceMCP(tmp_path / "artifacts")

    first = core.export_evidence_bundle(
        str(fit_path), str(tmp_path / "bundles"), run_id="export_test"
    )
    assert first["status"] == "ok"
    bundle = Path(first["result"]["bundle"])
    manifest = json.loads((bundle / "manifest.json").read_text(encoding="utf-8"))
    assert set(manifest["copied_inputs"]) == {
        "inputs/exafs_path.dat", "inputs/cif_path.cif"
    }
    for row in manifest["files"]:
        assert digest(bundle / row["path"]) == row["sha256"]

    second = core.export_evidence_bundle(
        str(fit_path), str(tmp_path / "bundles"), run_id="export_test"
    )
    assert second["status"] == "error"
    assert second["errors"][0]["code"] == "FileExistsError"


def test_mcp_transport_registers_seven_tools(tmp_path, monkeypatch):
    from mcp_servers.xafs_science_mcp import server

    monkeypatch.setattr(server.core, "artifact_root", tmp_path / "transport")
    tools = asyncio.run(server.mcp.list_tools())
    assert {tool.name for tool in tools} == {
        "inspect_spectrum", "calculate_nind", "generate_feff_paths", "run_fit",
        "validate_fit", "compare_fits", "export_evidence_bundle",
    }

    content, structured = asyncio.run(server.mcp.call_tool(
        "calculate_nind",
        {"kmin": 2.0, "kmax": 12.0, "rmin": 1.0, "rmax": 3.0,
         "n_variables": 5, "run_id": "transport_test"},
    ))
    assert content
    assert structured["status"] == "ok"

