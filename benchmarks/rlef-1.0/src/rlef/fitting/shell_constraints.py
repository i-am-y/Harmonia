"""Frozen structural shell identities and the study's sigma2 research prior.

The 0.003 A^2 floor is a user-specified room-temperature prior for this study,
not a universal consequence of a Debye model. Shell identities depend only on
the CIF and original FEFF geometry, never fitted distances or plot radial bins.
The assessment functions do not fit, modify parameter values, or mutate inputs.
"""

from copy import deepcopy
from functools import lru_cache
import hashlib
import json
import math
from pathlib import Path
from types import SimpleNamespace

import numpy as np

from . import calibration


SIGMA2_POLICY = {
    "schema": 1,
    "name": "room_temperature_sigma2_research_prior",
    "interpretation": "study-specific prior, not a universal Debye-model theorem",
    "global_floor_A2": 0.003,
    "global_scope": "every selected SS and MS path in standards and targets",
    "first_shell": "complete CrystalNN coordination at each original absorber site",
    "second_shell": {
        "definition": "nearest CIF neighbor radial group strictly beyond the outermost complete first-shell distance",
        "radial_group_span_tolerance_A": 0.005,
        "distance_comparison_tolerance_A": 1e-8,
        "scatterer_rule": "do not split a geometric shell by scattering element",
        "distance_source": "fixed CIF and original FEFF paths.dat geometry or rounded Reff",
        "neighbor_search_radius_A": 7.0,
        "maximum_neighbor_search_radius_A": 30.0,
        "SS_only": True,
        "never_use": "fitted R, selected-path subsets, radial-resolution reporting bins, calibration-standard sigma2",
    },
    "second_shell_lower_bound": "max(0.003, max complete same-sample same-absorber-site first-shell [sigma2 - standard_uncertainty])",
    "uncertainty_multiplier": 1.0,
    "missing_reference_rule": "indeterminate; never substitute zero uncertainty or a selected first-shell subset",
    "numerical_tolerance_A2": 1e-12,
    "projection_max_iterations": 8,
}


def sigma2_policy_sha256():
    """Hash the complete policy rather than just its global numerical floor."""
    return hashlib.sha256(
        json.dumps(
            SIGMA2_POLICY, sort_keys=True, ensure_ascii=False,
            separators=(",", ":"), allow_nan=False,
        ).encode("utf-8")
    ).hexdigest()


shell_constraint_policy_sha256 = sigma2_policy_sha256


def _issue(reason, message, **details):
    return dict(reason=reason, message=message, **details)


@lru_cache(maxsize=256)
def _second_coordination(cif, file_sha256, site, first_outer_distance):
    """Get the next fixed geometric neighbor group, with complete-link span."""
    from pymatgen.core import Structure

    structure = Structure.from_file(cif)
    structure.remove_oxidation_states()
    if not structure.is_ordered:
        raise ValueError("Shell constraints require an explicit ordered CIF.")
    rule = SIGMA2_POLICY["second_shell"]
    radius = max(rule["neighbor_search_radius_A"], first_outer_distance + 0.5)
    limit = max(rule["maximum_neighbor_search_radius_A"], radius)
    while True:
        rows = []
        for neighbor in structure.get_neighbors(structure[int(site)], radius):
            distance = float(np.linalg.norm(neighbor.coords - structure[int(site)].coords))
            if distance <= first_outer_distance + rule["distance_comparison_tolerance_A"]:
                continue
            rows.append(dict(
                scatterer=neighbor.specie.symbol, distance_A=distance,
                site_index=int(neighbor.index), image=[int(x) for x in neighbor.image],
            ))
        if rows:
            rows.sort(key=lambda row: (row["distance_A"], row["scatterer"], row["site_index"]))
            minimum = rows[0]["distance_A"]
            # Anchor at the minimum: short chained gaps cannot merge higher shells.
            selected = [row for row in rows if row["distance_A"] - minimum
                        <= rule["radial_group_span_tolerance_A"]]
            return dict(
                site=int(site), coordination_number=len(selected), neighbors=selected,
                first_shell_outer_distance_A=float(first_outer_distance),
                distance_range_A=[minimum, max(row["distance_A"] for row in selected)],
                neighbor_search_radius_A=float(radius),
            )
        if radius >= limit:
            raise ValueError(f"No CIF neighbors beyond the complete first shell at absorber site {site} within {limit:g} A.")
        radius = min(limit, radius * 1.5)


def _matching_path_ids(paths, neighbors):
    """Identify geometric membership even when a complete FEFF pool is absent."""
    rule = calibration.FIRST_SHELL_POLICY["structure_rule"]
    result = []
    for path in paths:
        if path.kind != "SS" or path.nleg != 2:
            continue
        geometry = calibration._ss_geometry_distance(path.filepath)
        distance = path.reff if geometry is None else geometry
        tolerance = (rule["rounded_reff_tolerance_A"] if geometry is None
                     else rule["geometry_distance_tolerance_A"])
        if any(path.atoms == (row["scatterer"],)
               and abs(path.reff - row["distance_A"]) <= rule["distance_match_tolerance_A"]
               and abs(distance - row["distance_A"]) <= tolerance
               for row in neighbors):
            result.append(path.id)
    return result


def _one_site_model(model, site):
    groups = []
    for group in model.groups:
        paths = [path for path in group.paths if int(path.site) == int(site)]
        if paths:
            groups.append(SimpleNamespace(paths=paths, id=group.id))
    return SimpleNamespace(cif=model.cif, sites=[dict(index=int(site))], groups=groups)


def build_shell_manifest(model, calibrating=False):
    """Bind all candidate paths to fixed structural shells and retain omissions.

    A failed full first-shell assignment is never replaced with a smaller
    reference set. Complete assignments at other absorber sites can be audited
    independently. A target may omit higher shells, but a selected second-shell
    path requires all first-shell references at its own absorber site.
    """
    paths = [path for group in model.groups for path in group.paths]
    manifest = dict(
        policy=deepcopy(SIGMA2_POLICY), policy_sha256=sigma2_policy_sha256(),
        calibrating=bool(calibrating), cif=str(model.cif), paths=[], sites=[],
        first_required_by_site={}, second_required_by_site={}, mapping_unknown=[],
    )
    first_by_site, structural_by_site = {}, {}
    cif = Path(model.cif).resolve()
    site_ids = [int(site["index"]) for site in model.sites]
    full_error = None
    try:
        _, structural = calibration._select_paths(model)
        structural_by_site = {int(row["site"]): row for row in structural}
        first_by_site = {int(row["site"]): [p["path_id"] for p in row["selected_paths"]]
                         for row in structural}
    except Exception as error:
        full_error = str(error)
        manifest["mapping_unknown"].append(_issue("first_shell_assignment", full_error))
        try:
            structural = calibration._first_coordination(
                str(cif), hashlib.sha256(cif.read_bytes()).hexdigest(), tuple(site_ids))
            structural_by_site = {int(row["site"]): row for row in structural}
        except Exception as structural_error:
            manifest["mapping_unknown"].append(_issue("first_shell_structure", str(structural_error)))
        for site in site_ids:
            try:
                _, rows = calibration._select_paths(_one_site_model(model, site))
                row = rows[0]
                structural_by_site[site] = row
                first_by_site[site] = [p["path_id"] for p in row["selected_paths"]]
            except Exception as local_error:
                manifest["mapping_unknown"].append(_issue(
                    "incomplete_first_shell_mapping", str(local_error), site_index=site))

    shells, verified = {}, {}
    for site in site_ids:
        site_paths = [path for path in paths if int(path.site) == site]
        first = deepcopy(structural_by_site.get(site))
        complete = site in first_by_site
        first_ids = first_by_site.get(site, [])
        if first and not complete:
            # These are only possible members, never a complete scoring reference.
            first_ids = _matching_path_ids(site_paths, first["neighbors"])
        manifest["first_required_by_site"][str(site)] = list(first_ids)
        for path_id in first_ids:
            shells[path_id], verified[path_id] = 1, complete
        record = dict(
            site_index=site, first_mapping_complete=complete,
            first_required_path_ids=list(first_ids), first_coordination=first,
            second_mapping_complete=False, second_required_path_ids=[],
            second_coordination=None, mapping_unknown=[],
        )
        if not complete:
            record["mapping_unknown"].append(_issue(
                "incomplete_first_shell_mapping", "Complete first-shell FEFF assignment is unavailable.", site_index=site))
        if not calibrating and first and first.get("neighbors"):
            try:
                outer = max(row["distance_A"] for row in first["neighbors"])
                second = _second_coordination(
                    str(cif), hashlib.sha256(cif.read_bytes()).hexdigest(), site, float(outer))
                record["second_coordination"] = deepcopy(second)
                candidates = [path for path in site_paths if path.kind == "SS" and path.nleg == 2]
                ids = _matching_path_ids(candidates, second["neighbors"])
                try:
                    assignment, _ = calibration._assign_complete_neighbors(second, candidates, [second])
                    ids = list(assignment)
                    record["second_mapping_complete"] = True
                except calibration.FirstShellCalibrationError as error:
                    record["mapping_unknown"].append(_issue(
                        "incomplete_second_shell_mapping", str(error), site_index=site))
                record["second_required_path_ids"] = list(ids)
                for path_id in ids:
                    # A chemical first coordination shell can have split lengths.
                    # It has priority over any broad rounded radial membership.
                    if path_id not in first_ids:
                        shells[path_id], verified[path_id] = 2, True
            except Exception as error:
                record["mapping_unknown"].append(_issue(
                    "second_shell_structure", str(error), site_index=site))
        manifest["second_required_by_site"][str(site)] = list(record["second_required_path_ids"])
        manifest["sites"].append(record)
        manifest["mapping_unknown"].extend(record["mapping_unknown"])

    sites = {row["site_index"]: row for row in manifest["sites"]}
    for pool_index, group in enumerate(model.groups):
        for path in group.paths:
            site = sites.get(int(path.site), {})
            shell = shells.get(path.id)
            if path.kind != "SS" or path.nleg != 2:
                shell = "MS"
            elif shell is None:
                shell = "other" if calibrating or site.get("second_coordination") else "unknown"
            manifest["paths"].append(dict(
                path_id=path.id, pool_index=pool_index, site=int(path.site),
                site_index=int(path.site), kind=path.kind, nleg=int(path.nleg),
                scatterers=list(path.atoms), reff_A=float(path.reff), shell=shell,
                structural_assignment_verified=bool(verified.get(path.id, shell in ("other", "MS"))),
            ))
    manifest["status"] = "complete" if not manifest["mapping_unknown"] else "indeterminate"
    if full_error is not None:
        manifest["full_first_shell_assignment_error"] = full_error
    return manifest


def _finite(value):
    return isinstance(value, (int, float, np.number)) and not isinstance(value, bool) and math.isfinite(float(value))


def assess_shell_constraints(path_rows, manifest):
    """Assess returned sigma2 values against the floor and same-site references.

    Only a selected structural second-shell SS path activates its complete
    first-shell reference requirement. All selected paths activate the floor.
    Missing first-shell paths or uncertainties stay explicitly indeterminate.
    """
    rows = list(path_rows)
    floor = float(SIGMA2_POLICY["global_floor_A2"])
    tolerance = float(SIGMA2_POLICY["numerical_tolerance_A2"])
    violations, unknown, references, bounds = [], [], [], []
    descriptions = {row["path_id"]: row for row in manifest.get("paths", [])}
    sites = {int(row["site_index"]): row for row in manifest.get("sites", [])}
    selected = {}
    seconds = {}
    for row in rows:
        path_id = row.get("path_id")
        if path_id in selected:
            unknown.append(_issue("duplicate_path", "A selected path occurs more than once.", path_id=path_id))
        selected[path_id] = row
        value = row.get("sigma2")
        if not _finite(value):
            unknown.append(_issue("invalid_sigma2", "sigma2 is absent or non-finite.", path_id=path_id))
        elif value < floor - tolerance:
            violations.append(dict(
                constraint="sigma2_floor", reason="below_global_sigma2_floor",
                path_id=path_id, actual_sigma2=float(value), required_lower_bound=floor,
                deficit=floor - float(value), message="sigma2 is below the study's 0.003 A^2 floor.",
            ))
        path = descriptions.get(path_id)
        if path is None:
            unknown.append(_issue("unmapped_path", "Selected path is absent from the frozen structural manifest.", path_id=path_id))
            continue
        site = int(path["site_index"])
        row_site = row.get("site", row.get("site_index", site))
        if row_site != site:
            unknown.append(_issue("absorber_site_mismatch", "Selected path site disagrees with its structural manifest.", path_id=path_id, site_index=site))
            continue
        if path["shell"] == "unknown":
            unknown.append(_issue("unknown_structural_shell", "Structural shell identity could not be established.", path_id=path_id, site_index=site))
        if path["kind"] == "SS" and path["shell"] == 2:
            seconds.setdefault(site, []).append(row)
    if manifest.get("calibrating"):
        for site, record in sites.items():
            required = record.get("first_required_path_ids", [])
            missing = [path_id for path_id in required if path_id not in selected]
            if not record.get("first_mapping_complete") or missing:
                unknown.append(_issue(
                    "incomplete_standard_first_shell", "Standard fitting must retain the complete structural first shell.",
                    site_index=site, missing_path_ids=missing))
    for site, second_rows in sorted(seconds.items()):
        record = sites.get(site, {})
        required = list(record.get("first_required_path_ids", []))
        bound = dict(
            site_index=site, lower_bound=None, required_first_path_ids=required,
            reference_path_ids=[], selected_second_path_ids=[row["path_id"] for row in second_rows],
        )
        bounds.append(bound)
        if not record.get("first_mapping_complete") or not required:
            unknown.append(_issue(
                "incomplete_first_shell_mapping", "Second-shell assessment needs a complete CIF-to-FEFF first-shell assignment.",
                site_index=site, required_first_path_ids=required))
            continue
        missing = [path_id for path_id in required if path_id not in selected]
        if missing:
            unknown.append(_issue(
                "missing_first_shell_paths", "Selected second-shell paths cannot use a truncated first-shell reference.",
                site_index=site, missing_path_ids=missing))
        local = []
        for path_id in required:
            row = selected.get(path_id)
            if row is None:
                continue
            value, error = row.get("sigma2"), row.get("sigma2_stderr")
            if not _finite(value) or not _finite(error) or error < 0:
                unknown.append(_issue(
                    "invalid_first_shell_uncertainty", "First-shell sigma2 and its finite nonnegative standard uncertainty are required.",
                    site_index=site, path_id=path_id))
                continue
            entry = dict(
                site_index=site, path_id=path_id, sigma2=float(value), stderr=float(error),
                lower_endpoint=float(value - error), uncertainty_multiplier=1.0,
            )
            references.append(entry)
            local.append(entry)
        if missing or len(local) != len(required):
            continue
        lower = max(floor, max(entry["lower_endpoint"] for entry in local))
        bound["lower_bound"] = lower
        bound["reference_path_ids"] = [entry["path_id"] for entry in local
                                       if abs(entry["lower_endpoint"] - lower) <= tolerance]
        for row in second_rows:
            value = row.get("sigma2")
            if _finite(value) and value < lower - tolerance:
                violations.append(dict(
                    constraint="second_shell_lower_bound", reason="below_same_site_first_shell_lower_endpoint",
                    path_id=row["path_id"], site_index=site, actual_sigma2=float(value),
                    required_lower_bound=lower, deficit=lower - float(value),
                    reference_path_ids=list(bound["reference_path_ids"]),
                    message="Second-shell sigma2 is below the largest complete same-site first-shell 1-sigma lower endpoint.",
                ))
    status = ("violated" if violations else "indeterminate" if unknown
              else "satisfied" if rows else "not_applicable")
    return dict(
        policy_sha256=sigma2_policy_sha256(), status=status,
        global_floor_A2=floor, violations=violations, unknown=unknown,
        site_lower_bounds=bounds, references=references,
    )
