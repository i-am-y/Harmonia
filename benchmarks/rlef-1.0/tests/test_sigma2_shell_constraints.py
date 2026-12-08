"""The study sigma2 prior must use complete, fixed, same-site SS references."""

from copy import deepcopy
from pathlib import Path

import pytest

from rlef.fitting import calibration
from rlef.fitting.model import FitModel, PathGroup, PathSpec
from rlef.fitting import shell_constraints as constraints


def manifest_for(sites=(0,), calibrating=False):
    paths, records = [], []
    for site in sites:
        first = [f"s{site}_a", f"s{site}_b"]
        second = f"s{site}_second"
        for path_id, shell in [(first[0], 1), (first[1], 1), (second, 2)]:
            paths.append(dict(path_id=path_id, site=site, site_index=site, shell=shell, kind="SS"))
        records.append(dict(site_index=site, first_mapping_complete=True,
                            first_required_path_ids=first, second_required_path_ids=[second]))
    return dict(paths=paths, sites=records, calibrating=calibrating)


def rows_for(site=0, second=0.005):
    return [
        dict(path_id=f"s{site}_a", site=site, sigma2=0.006, sigma2_stderr=0.001),
        dict(path_id=f"s{site}_b", site=site, sigma2=0.004, sigma2_stderr=0.0002),
        dict(path_id=f"s{site}_second", site=site, sigma2=second, sigma2_stderr=0.0005),
    ]


def test_second_shell_uses_maximum_complete_first_lower_endpoint():
    result = constraints.assess_shell_constraints(rows_for(second=0.0049), manifest_for())
    assert result["status"] == "violated"
    assert result["site_lower_bounds"][0]["lower_bound"] == pytest.approx(0.005)
    assert result["site_lower_bounds"][0]["reference_path_ids"] == ["s0_a"]
    assert result["violations"][0]["path_id"] == "s0_second"
    assert result["violations"][0]["required_lower_bound"] == pytest.approx(0.005)
    assert len(result["references"]) == 2


def test_equality_is_admissible_and_uncertainty_is_one_sigma():
    result = constraints.assess_shell_constraints(rows_for(second=0.005), manifest_for())
    assert result["status"] == "satisfied"
    assert result["references"][0]["uncertainty_multiplier"] == 1
    assert result["references"][0]["lower_endpoint"] == pytest.approx(0.005)


def test_sites_are_independent_not_scattering_element_or_group_averages():
    rows = rows_for(0, 0.005) + rows_for(4, 0.0041)
    rows[3].update(sigma2=0.004, sigma2_stderr=0.0005)
    result = constraints.assess_shell_constraints(rows, manifest_for((0, 4)))
    assert result["status"] == "satisfied"
    bounds = {row["site_index"]: row["lower_bound"] for row in result["site_lower_bounds"]}
    assert bounds[0] == pytest.approx(0.005)
    assert bounds[4] == pytest.approx(0.0038)
    assert result["site_lower_bounds"][1]["reference_path_ids"] == ["s4_b"]


def test_floor_clips_negative_first_errorbar_endpoints():
    rows = rows_for(second=0.003)
    rows[0].update(sigma2=0.0035, sigma2_stderr=0.001)
    rows[1].update(sigma2=0.0032, sigma2_stderr=0.002)
    result = constraints.assess_shell_constraints(rows, manifest_for())
    assert result["status"] == "satisfied"
    assert result["site_lower_bounds"][0]["lower_bound"] == 0.003
    assert result["site_lower_bounds"][0]["reference_path_ids"] == []


@pytest.mark.parametrize("error", [None, float("nan"), float("inf"), -0.001])
def test_missing_or_invalid_uncertainty_is_not_zero(error):
    rows = rows_for()
    rows[1]["sigma2_stderr"] = error
    result = constraints.assess_shell_constraints(rows, manifest_for())
    assert result["status"] == "indeterminate"
    assert result["site_lower_bounds"][0]["lower_bound"] is None
    assert any(item["reason"] == "invalid_first_shell_uncertainty" for item in result["unknown"])


def test_selected_subset_cannot_reduce_first_shell_reference_requirement():
    rows = rows_for()
    del rows[1]
    result = constraints.assess_shell_constraints(rows, manifest_for())
    assert result["status"] == "indeterminate"
    assert result["site_lower_bounds"][0]["lower_bound"] is None
    assert any(item.get("missing_path_ids") == ["s0_b"] for item in result["unknown"])


def test_incomplete_cif_mapping_cannot_be_treated_as_selected_first_shell():
    manifest = manifest_for()
    manifest["sites"][0].update(first_mapping_complete=False, first_required_path_ids=["s0_a"])
    result = constraints.assess_shell_constraints(rows_for(), manifest)
    assert result["status"] == "indeterminate"
    assert result["site_lower_bounds"][0]["lower_bound"] is None


def test_only_selected_second_shell_requires_uncertainty_references():
    rows = rows_for()[:2]
    rows[0]["sigma2_stderr"] = None
    result = constraints.assess_shell_constraints(rows, manifest_for())
    assert result["status"] == "satisfied"
    assert result["site_lower_bounds"] == []


def test_ms_is_not_a_second_coordination_shell_but_global_floor_applies():
    manifest = manifest_for()
    manifest["paths"].append(dict(path_id="ms", site=0, site_index=0, kind="MS", shell="MS"))
    result = constraints.assess_shell_constraints([
        dict(path_id="ms", site=0, sigma2=0.0029, sigma2_stderr=None)
    ], manifest)
    assert result["status"] == "violated"
    assert result["site_lower_bounds"] == []
    assert result["violations"][0]["constraint"] == "sigma2_floor"
    assert result["violations"][0]["required_lower_bound"] == 0.003


def test_standard_floor_is_applied_and_complete_first_shell_is_required():
    rows = rows_for()[:2]
    result = constraints.assess_shell_constraints(rows, manifest_for(calibrating=True))
    assert result["status"] == "satisfied"
    assert result["site_lower_bounds"] == []
    assert constraints.assess_shell_constraints(rows[:1], manifest_for(calibrating=True))["status"] == "indeterminate"
    rows[0]["sigma2"] = 0.002
    assert constraints.assess_shell_constraints(rows, manifest_for(calibrating=True))["status"] == "violated"


def test_manifest_site_controls_references_and_input_is_not_mutated():
    manifest, rows = manifest_for(), rows_for()
    saved_manifest, saved_rows = deepcopy(manifest), deepcopy(rows)
    rows[2]["site"] = 7
    mismatch_rows = deepcopy(rows)
    result = constraints.assess_shell_constraints(rows, manifest)
    assert result["status"] == "indeterminate"
    assert any(item["reason"] == "absorber_site_mismatch" for item in result["unknown"])
    assert manifest == saved_manifest
    assert rows == mismatch_rows
    assert saved_rows[2]["site"] == 0


def make_path(path_id, distance, atom="O", site=0, degen=1, kind="SS"):
    return PathSpec(path_id, path_id, distance, degen, site, 1.0,
                    2 if kind == "SS" else 3, kind, (atom,), 1.0)


def coordinate_row(site, neighbors):
    return dict(site=site, coordination_number=len(neighbors), warnings=[], neighbors=[
        dict(scatterer=atom, distance_A=distance, site_index=index + 1, image=[0, 0, 0])
        for index, (atom, distance) in enumerate(neighbors)
    ])


def make_model(tmp_path, paths, sites=(0,)):
    cif = tmp_path / "audit.cif"
    cif.write_text("synthetic geometry fixture", encoding="utf8")
    return FitModel(str(cif), "Fe", "K", 7112,
                    [PathGroup(path.id, [path], path.kind, path.atoms) for path in paths],
                    [dict(index=site, fraction=1.0 / len(sites)) for site in sites])


def test_manifest_uses_complete_split_structural_first_shell_not_radial_bins(tmp_path, monkeypatch):
    paths = [make_path("short", 1.9, degen=3), make_path("long", 2.1, degen=3),
             make_path("second_fe", 3.0, "Fe", degen=4),
             make_path("second_o", 3.003, "O", degen=2),
             make_path("higher", 3.009, "O"), make_path("ms", 2.0, kind="MS")]
    model = make_model(tmp_path, paths)
    first = coordinate_row(0, [("O", 1.9)] * 3 + [("O", 2.1)] * 3)
    second = coordinate_row(0, [("Fe", 3.0)] * 4 + [("O", 3.003)] * 2)
    monkeypatch.setattr(calibration, "_first_coordination", lambda *args: [first])
    monkeypatch.setattr(constraints, "_second_coordination", lambda *args: second)
    manifest = constraints.build_shell_manifest(model)
    by_id = {row["path_id"]: row for row in manifest["paths"]}
    assert by_id["short"]["shell"] == by_id["long"]["shell"] == 1
    assert by_id["second_fe"]["shell"] == by_id["second_o"]["shell"] == 2
    assert by_id["higher"]["shell"] == "other"
    assert by_id["ms"]["shell"] == "MS"
    assert manifest["first_required_by_site"]["0"] == ["short", "long"]
    assert manifest["sites"][0]["first_mapping_complete"]
    assert manifest["sites"][0]["second_mapping_complete"]
    assert [row["pool_index"] for row in manifest["paths"]] == list(range(6))
    rows = [dict(path_id="short", sigma2=0.005, sigma2_stderr=0.001, R=15),
            dict(path_id="long", sigma2=0.007, sigma2_stderr=0.002, R=20),
            dict(path_id="second_fe", sigma2=0.005, sigma2_stderr=0.001, R=0.5)]
    assert constraints.assess_shell_constraints(rows, manifest)["status"] == "satisfied"
    assert constraints.assess_shell_constraints(rows, manifest)["site_lower_bounds"][0]["lower_bound"] == pytest.approx(0.005)


def test_missing_original_first_path_survives_as_explicit_mapping_error(tmp_path, monkeypatch):
    model = make_model(tmp_path, [make_path("short", 1.9, degen=3), make_path("second", 3.0)])
    first = coordinate_row(0, [("O", 1.9)] * 3 + [("O", 2.1)] * 3)
    second = coordinate_row(0, [("O", 3.0)])
    monkeypatch.setattr(calibration, "_first_coordination", lambda *args: [first])
    monkeypatch.setattr(constraints, "_second_coordination", lambda *args: second)
    manifest = constraints.build_shell_manifest(model)
    assert manifest["status"] == "indeterminate"
    assert not manifest["sites"][0]["first_mapping_complete"]
    assert len(manifest["sites"][0]["first_coordination"]["neighbors"]) == 6
    rows = [dict(path_id="short", sigma2=0.006, sigma2_stderr=0.001),
            dict(path_id="second", sigma2=0.005, sigma2_stderr=0.001)]
    assert constraints.assess_shell_constraints(rows, manifest)["status"] == "indeterminate"


def test_unrelated_site_can_have_complete_mapping_when_another_site_fails(tmp_path, monkeypatch):
    paths = [make_path("s0short", 1.9), make_path("s0second", 3.0),
             make_path("s4first", 2.0, site=4), make_path("s4second", 3.5, site=4)]
    model = make_model(tmp_path, paths, sites=(0, 4))
    first = [coordinate_row(0, [("O", 1.9), ("O", 2.1)]), coordinate_row(4, [("O", 2.0)])]
    monkeypatch.setattr(calibration, "_first_coordination",
                        lambda cif, sha, sites: [row for row in first if row["site"] in sites])
    monkeypatch.setattr(constraints, "_second_coordination",
                        lambda cif, sha, site, outer: coordinate_row(site, [("O", 3.0 if site == 0 else 3.5)]))
    manifest = constraints.build_shell_manifest(model)
    sites = {row["site_index"]: row for row in manifest["sites"]}
    assert not sites[0]["first_mapping_complete"]
    assert sites[4]["first_mapping_complete"]
    rows = [dict(path_id="s4first", site=4, sigma2=0.005, sigma2_stderr=0.001),
            dict(path_id="s4second", site=4, sigma2=0.004, sigma2_stderr=0.001)]
    assert constraints.assess_shell_constraints(rows, manifest)["status"] == "satisfied"


def test_actual_cif_second_shell_is_complete_link_geometry_not_scatterer_bins(tmp_path):
    from pymatgen.core import Lattice, Structure
    cif = tmp_path / "fixed_geometry.cif"
    # Distinct species share the second structural radial group. A third near
    # neighbor at 3.008 A must not chain through the 3.004 A neighbor.
    structure = Structure(Lattice.cubic(20), ["Fe", "O", "Fe", "O", "O"],
                          [[0, 0, 0], [2, 0, 0], [3, 0, 0], [0, 3.004, 0], [0, 0, 3.008]],
                          coords_are_cartesian=True)
    structure.to(filename=str(cif), fmt="cif")
    second = constraints._second_coordination(str(cif), "fixture", 0, 2.0)
    assert sorted(row["scatterer"] for row in second["neighbors"]) == ["Fe", "O"]
    assert second["distance_range_A"] == pytest.approx([3.0, 3.004])


def test_policy_has_stable_hash_and_is_a_research_prior():
    assert constraints.SIGMA2_POLICY["global_floor_A2"] == 0.003
    assert constraints.SIGMA2_POLICY["projection_max_iterations"] == 8
    assert "not a universal" in constraints.SIGMA2_POLICY["interpretation"]
    assert constraints.sigma2_policy_sha256() == constraints.shell_constraint_policy_sha256()
    assert len(constraints.sigma2_policy_sha256()) == 64


def test_no_selected_paths_is_explicitly_not_applicable():
    assert constraints.assess_shell_constraints([], manifest_for())["status"] == "not_applicable"
