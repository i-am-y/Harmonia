"""Installed package entry points and portable input contracts."""
from pathlib import Path
import json
import subprocess
import sys
import numpy as np
import pytest
import rlef
from rlef.main import parser, make_settings
from rlef.preprocess.reader import read_xafs


def test_installed_version_entrypoint_from_unrelated_directory(tmp_path):
    result = subprocess.run([sys.executable, "-m", "rlef", "--version"], cwd=tmp_path,
                            text=True, capture_output=True, check=True)
    assert result.stdout.strip() == "RLEF 1.0"
    assert rlef.__version__ == "1.0"


def test_cli_and_api_physical_defaults_agree():
    cli = make_settings(parser().parse_args([]))
    assert cli.physics == rlef.PhysicsConfig()
    assert cli.physics.sigma2 == (0.003, 0.020)


def test_cache_override_is_outside_installed_package(tmp_path, monkeypatch):
    monkeypatch.setenv("RLEF_CACHE_DIR", str(tmp_path / "cache"))
    assert rlef.default_cache_dir() == (tmp_path / "cache").resolve()


def test_explicit_feff_override_and_invalid_override(tmp_path, monkeypatch):
    from rlef._engine.feff_io import find_feff6l
    executable = tmp_path / "feff6l"
    executable.write_text("placeholder", encoding="utf-8")
    executable.chmod(0o755)
    monkeypatch.setenv("RLEF_FEFF6L", str(executable))
    assert find_feff6l() == str(executable.resolve())
    monkeypatch.setenv("RLEF_FEFF6L", str(tmp_path / "missing"))
    with pytest.raises(RuntimeError, match="RLEF_FEFF6L"):
        find_feff6l()


def test_transmission_reader_handles_kev_and_duplicate_energies(tmp_path):
    energy = np.linspace(8.7, 10.0, 40)
    mu = np.linspace(.2, 1.2, 40)
    rows = np.column_stack([energy, np.full(40, 1000.), 1000 * np.exp(-mu)])
    rows = np.vstack([rows, rows[10]])
    path = tmp_path / "transmission.csv"
    np.savetxt(path, rows, delimiter=",", header="energy_keV,I0,I1", comments="")
    result = read_xafs(path, verbose=False)
    np.testing.assert_allclose(result["energy"], energy * 1000)
    np.testing.assert_allclose(result["mu"], mu)
    assert result["meta"]["duplicates"] == 1


def test_ambiguous_small_energy_requires_units(tmp_path):
    path = tmp_path / "ambiguous.txt"
    np.savetxt(path, np.column_stack([np.linspace(8.7, 10., 40), np.linspace(.2, 1.2, 40)]))
    with pytest.raises(ValueError, match="specify --energy-unit"):
        read_xafs(path, verbose=False)


def test_saved_result_can_be_read_without_fitting(tmp_path):
    data = dict(S02=.82, S02_stderr=.02, R_factor=.014, paths=[], quality=dict(status="review"))
    (tmp_path / "result.json").write_text(json.dumps(data), encoding="utf-8")
    result = rlef.load_result(tmp_path)
    assert (result.s02, result.r_factor, result.status) == (.82, .014, "review")


def test_publication_style_has_closed_frame_and_no_top_right_ticks():
    from rlef.plotting import publication_style
    import matplotlib as mpl
    with publication_style(rlef.PlotOptions(font_family="DejaVu Sans")):
        assert not mpl.rcParams["axes.grid"]
        assert not mpl.rcParams["xtick.top"]
        assert not mpl.rcParams["ytick.right"]
        assert mpl.rcParams["font.weight"] == "normal"
