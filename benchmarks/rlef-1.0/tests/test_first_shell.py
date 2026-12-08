"""First-shell definition and FT isolation must not silently alter a standard."""

from pathlib import Path
from types import SimpleNamespace
import hashlib

import numpy as np
import pytest

from rlef.config import Settings
from rlef.fitting import calibration as cal
from rlef.fitting.model import FitModel, PathGroup, PathSpec




def make_path(path_id, reff, site=0, weight=1.0, degen=1, atom="O", kind="SS"):
    return PathSpec(
        path_id,
        path_id,
        reff,
        degen,
        site,
        weight,
        2 if kind == "SS" else 3,
        kind,
        (atom,),
        1.0,
    )


def model_for(tmp_path, paths, sites=None):
    cif = tmp_path / "standard.cif"
    cif.write_text("synthetic audit input", encoding="utf8")
    return FitModel(
        str(cif),
        "Fe",
        "K",
        7112,
        [PathGroup(p.id, [p], p.kind, p.atoms) for p in paths],
        sites or [dict(index=0, fraction=1.0)],
    )


def coordinate_rows(site, distances, atom="O"):
    return dict(
        site=site,
        coordination_number=len(distances),
        warnings=[],
        neighbors=[
            dict(scatterer=atom, distance_A=d, site_index=1, image=[0, 0, 0])
            for d in distances
        ],
    )


def test_complete_split_shell_keeps_site_weights_and_degeneracies(
    tmp_path, monkeypatch
):
    paths = [
        make_path("short", 1.9, 0, 0.25, 3),
        make_path("long", 2.1, 0, 0.25, 3),
        make_path("other_site", 2.0, 8, 0.75, 6),
        make_path("higher", 3.0, 0, 0.25, 12),
    ]
    model = model_for(
        tmp_path, paths, [dict(index=0, fraction=0.25), dict(index=8, fraction=0.75)]
    )
    monkeypatch.setattr(
        cal,
        "_first_coordination",
        lambda *a: [
            coordinate_rows(0, [1.9] * 3 + [2.1] * 3),
            coordinate_rows(8, [2.0] * 6),
        ],
    )
    groups, audit = cal._select_paths(model)
    assert [g.id for g in groups] == ["short", "long", "other_site"]
    assert all(g.paths[0] is paths[i] for i, g in enumerate(groups))
    assert sum(p.degen * p.weight for g in groups for p in g.paths) == 6
    assert [r["coordination_number"] for r in audit] == [6, 6]


def test_pool_cap_cannot_remove_fixed_contribution(tmp_path, monkeypatch):
    model = model_for(tmp_path, [make_path("short", 1.9, degen=3)])
    monkeypatch.setattr(
        cal,
        "_first_coordination",
        lambda *a: [coordinate_rows(0, [1.9] * 3 + [2.1] * 3)],
    )
    with pytest.raises(cal.FirstShellCalibrationError, match="0 matching FEFF"):
        cal._select_paths(model)


def test_partial_crystalnn_degeneracy_is_rejected(tmp_path, monkeypatch):
    model = model_for(tmp_path, [make_path("short", 1.9, degen=6)])
    monkeypatch.setattr(
        cal, "_first_coordination", lambda *a: [coordinate_rows(0, [1.9] * 3)]
    )
    with pytest.raises(cal.FirstShellCalibrationError, match="disagrees"):
        cal._select_paths(model)


def test_nearby_split_paths_match_without_broad_tolerance_ambiguity(tmp_path, monkeypatch):
    paths = [make_path("short", 2.2424, degen=2), make_path("long", 2.2442, degen=2)]
    model = model_for(tmp_path, paths)
    monkeypatch.setattr(
        cal, "_first_coordination",
        lambda *a: [coordinate_rows(0, [2.2424484] * 2 + [2.2442071] * 2)],
    )
    groups, audit = cal._select_paths(model)
    assert [g.id for g in groups] == ["short", "long"]
    assert [p["degeneracy"] for p in audit[0]["selected_paths"]] == [2, 2]


def test_same_rounded_reff_uses_original_six_decimal_geometry(tmp_path, monkeypatch):
    # The two paths have the same printed Reff but distinguishable geometry.
    paths_file = tmp_path / "paths.dat"
    paths_file.write_text(
        " 3 2 1.000 index, nleg, degeneracy, r= 2.7315\n"
        " x y z ipot label\n"
        " -1.969030 1.136820 -1.513780 2 'O'\n"
        " 0.000000 0.000000 0.000000 0 'La'\n"
        " 4 2 2.000 index, nleg, degeneracy, r= 2.7315\n"
        " x y z ipot label\n"
        " 1.969070 1.136820 -1.513780 2 'O'\n"
        " 0.000000 0.000000 0.000000 0 'La'\n",
        encoding="utf8",
    )
    paths = [make_path("split_one", 2.7315, degen=1), make_path("split_two", 2.7315, degen=2)]
    for path, filename in zip(paths, ["feff0003.dat", "feff0004.dat"]):
        path.filepath = str(tmp_path / filename)
    model = model_for(tmp_path, paths)
    monkeypatch.setattr(
        cal, "_first_coordination",
        lambda *a: [coordinate_rows(0, [2.7314754008, 2.7315037891, 2.7315037891])],
    )
    groups, audit = cal._select_paths(model)
    assert [g.id for g in groups] == ["split_one", "split_two"]
    assert [p["degeneracy"] for p in audit[0]["selected_paths"]] == [1, 2]
    assert all(p["match_distance"]["source"] == "paths.dat Cartesian geometry"
               for p in audit[0]["selected_paths"])


def test_original_degeneracies_resolve_equivalent_neighbor_permutations(tmp_path, monkeypatch):
    paths = [make_path("one", 2.0, degen=1), make_path("two", 2.0, degen=2)]
    model = model_for(tmp_path, paths)
    monkeypatch.setattr(
        cal, "_first_coordination", lambda *a: [coordinate_rows(0, [2.0] * 3)]
    )
    groups, _ = cal._select_paths(model)
    assert [g.id for g in groups] == ["one", "two"]


def test_distinct_feasible_path_sets_remain_explicitly_ambiguous(tmp_path, monkeypatch):
    paths = [make_path("candidate_a", 2.0, degen=3), make_path("candidate_b", 2.0, degen=3)]
    model = model_for(tmp_path, paths)
    monkeypatch.setattr(
        cal, "_first_coordination", lambda *a: [coordinate_rows(0, [2.0] * 3)]
    )
    with pytest.raises(cal.FirstShellCalibrationError, match="Ambiguous complete"):
        cal._select_paths(model)


def fake_theory(monkeypatch, peaks):
    import larch.xafs

    monkeypatch.setattr(
        larch.xafs,
        "feffpath",
        lambda filepath, **kw: SimpleNamespace(peak=peaks[filepath]),
    )
    monkeypatch.setattr(
        larch.xafs,
        "path2chi",
        lambda path, **kw: setattr(path, "chi", np.full(len(kw["k"]), path.peak)),
    )

    def xftf(group, **kwargs):
        group.r = np.arange(0, 8, 0.01)
        group.chir_mag = np.exp(-(((group.r - group.chi[0]) / 0.15) ** 2))

    monkeypatch.setattr(larch.xafs, "xftf", xftf)


def test_window_follows_uncorrected_ft_peak_instead_of_reff(tmp_path, monkeypatch):
    paths = [make_path("first", 2.5), make_path("higher", 3.6)]
    model = model_for(tmp_path, paths)
    fake_theory(monkeypatch, {"first": 2.05, "higher": 3.15})
    rmax, diagnostic = cal._theoretical_window(
        model, model.groups[:1], Settings(), 3, 13, None
    )
    assert 2.2 < rmax < 3.0
    assert diagnostic["first_peak_range_A"] == [2.05, 2.05]
    assert diagnostic["next_excluded_peak_A"] == pytest.approx(3.15)
    with pytest.raises(cal.FirstShellCalibrationError, match="Requested calibration"):
        cal._theoretical_window(model, model.groups[:1], Settings(), 3, 13, 3.5)


def test_unresolved_higher_shell_does_not_rescue_calibration(tmp_path, monkeypatch):
    paths = [make_path("first", 2.5), make_path("higher", 2.7)]
    model = model_for(tmp_path, paths)
    fake_theory(monkeypatch, {"first": 2.05, "higher": 2.15})
    with pytest.raises(cal.FirstShellCalibrationError, match="cannot be isolated"):
        cal._theoretical_window(model, model.groups[:1], Settings(), 3, 13, None)


