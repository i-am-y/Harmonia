"""Frozen, structure-based first-coordination-shell selection for S02.

Selection never depends on a fitted residual, fitted parameters, or a method's
path policy. Split distances and inequivalent absorber sites are retained.
The objective window uses uncorrected theoretical Fourier peaks, not Reff.
"""

from dataclasses import replace
from functools import lru_cache
import hashlib
import json
from pathlib import Path
import re
import warnings

import numpy as np


FIRST_SHELL_POLICY = {
    "schema": 2,
    "name": "complete_crystalnn_first_coordination_shell",
    "structure_rule": {
        "algorithm": "pymatgen.analysis.local_env.CrystalNN",
        "cation_anion": False,
        "distance_cutoffs": [0.5, 1.0],
        "x_diff_weight": 0.0,
        "porous_adjustment": False,
        "weighted_cn": False,
        "search_cutoff_A": 7.0,
        "fingerprint_length": None,
        "site_rule": "independent coordination at every original absorbing site",
        "distance_match_tolerance_A": 0.005,
        "assignment_rule": "unique complete bipartite assignment with original FEFF degeneracies",
        "distance_source": "six-decimal paths.dat SS Cartesian geometry when available; otherwise rounded Reff",
        "geometry_distance_tolerance_A": 0.00001,
        "rounded_reff_tolerance_A": 0.000051,
        "ambiguity_rule": "reject distinct feasible selected path sets; permutations of identical neighbors are equivalent",
        "degeneracy_match_tolerance": 0.02,
        "retain_split_subshells": True,
        "retain_original_degeneracies_and_site_fractions": True,
    },
    "window_rule": {
        "algorithm": "unfitted_individual_path_FT_peak_separation",
        "s02": 0.85,
        "sigma2_A2": 0.005,
        "deltar_A": 0.0,
        "e0_eV": 0.0,
        "window": "hanning",
        "kstep_Ainv": 0.05,
        "peak_search_relative_reff_A": [-1.4, 0.25],
        "excluded_path_reff_margin_A": 1.5,
        "minimum_peak_separation": "pi/(2*(kmax-kmin))",
        "boundary": "minimum normalized path envelope between separated peaks",
        "minimum_peak_padding": "half radial resolution",
        "requested_window": "must retain all first-shell peaks and exclude next peak",
        "limitation": "peak isolation does not eliminate Fourier leakage",
    },
    "failure_rule": "do not add higher shells, drop sites, or remove fixed contributions",
}


def policy_sha256():
    return hashlib.sha256(
        json.dumps(FIRST_SHELL_POLICY, sort_keys=True).encode("utf-8")
    ).hexdigest()


class FirstShellCalibrationError(ValueError):
    """A first-shell calibration cannot be constructed without silent omissions."""

    def __init__(self, message, metadata=None):
        super().__init__(message)
        self.metadata = metadata or {}


@lru_cache(maxsize=256)
def _first_coordination(cif, file_sha256, site_indices):
    """Read chemical coordination independently of the FEFF path cap."""
    from pymatgen.core import Structure
    from pymatgen.analysis.local_env import CrystalNN

    structure = Structure.from_file(cif)
    structure.remove_oxidation_states()
    if not structure.is_ordered:
        raise FirstShellCalibrationError(
            "First-shell calibration requires an explicit ordered CIF."
        )
    options = FIRST_SHELL_POLICY["structure_rule"]
    finder = CrystalNN(
        cation_anion=options["cation_anion"],
        distance_cutoffs=tuple(options["distance_cutoffs"]),
        x_diff_weight=options["x_diff_weight"],
        porous_adjustment=options["porous_adjustment"],
        weighted_cn=options["weighted_cn"],
        search_cutoff=options["search_cutoff_A"],
        fingerprint_length=options["fingerprint_length"],
    )
    result = []
    for index in site_indices:
        with warnings.catch_warnings(record=True) as caught:
            warnings.simplefilter("always")
            neighbors = finder.get_nn_info(structure, index)
        if not neighbors:
            raise FirstShellCalibrationError(
                f"CrystalNN found no first-coordination neighbors at absorber site {index}."
            )
        rows = []
        for neighbor in neighbors:
            # PeriodicSite.distance() can fold a periodic neighbor image back
            # onto the central site. Its explicit Cartesian image is required.
            distance = float(
                np.linalg.norm(neighbor["site"].coords - structure[index].coords)
            )
            if not np.isfinite(distance) or distance <= 0:
                raise FirstShellCalibrationError("Invalid CIF neighbor-image distance.")
            rows.append(
                dict(
                    scatterer=neighbor["site"].specie.symbol,
                    distance_A=distance,
                    site_index=int(neighbor["site_index"]),
                    image=[int(x) for x in neighbor["image"]],
                )
            )
        result.append(
            dict(
                site=int(index),
                coordination_number=len(rows),
                neighbors=sorted(rows, key=lambda x: (x["distance_A"], x["scatterer"])),
                warnings=list(dict.fromkeys(str(item.message) for item in caught)),
            )
        )
    return result


def _select_paths(model):
    cif = Path(model.cif).resolve()
    sites = tuple(int(s["index"]) for s in model.sites)
    if not sites or len(set(sites)) != len(sites):
        raise FirstShellCalibrationError(
            "Absorber-site manifest is absent or duplicated."
        )
    structure_rows = _first_coordination(
        str(cif), hashlib.sha256(cif.read_bytes()).hexdigest(), sites
    )
    degeneracy_tolerance = FIRST_SHELL_POLICY["structure_rule"][
        "degeneracy_match_tolerance"
    ]
    paths = [p for g in model.groups for p in g.paths if p.kind == "SS" and p.nleg == 2]
    selected_ids, diagnostics = set(), []
    for row in structure_rows:
        neighbors = row["neighbors"]
        matches, distance_audit = _assign_complete_neighbors(
            row, [p for p in paths if p.site == row["site"]], structure_rows
        )
        selected = []
        for path in paths:
            if not matches.get(path.id):
                continue
            count = len(matches[path.id])
            if abs(path.degen - count) > degeneracy_tolerance:
                raise FirstShellCalibrationError(
                    f"FEFF degeneracy {path.degen:g} disagrees with complete first-shell "
                    f"CIF count {count} for {path.id}; do not renormalize the path.",
                    {"structural_coordination": structure_rows},
                )
            selected_ids.add(path.id)
            selected.append(
                dict(
                    path_id=path.id,
                    reff_A=path.reff,
                    degeneracy=path.degen,
                    site_weight=path.weight,
                    match_distance=distance_audit[path.id],
                )
            )
        diagnostics.append({**row, "selected_paths": selected})
    groups = []
    for group in model.groups:
        retained = [p for p in group.paths if p.id in selected_ids]
        if retained:
            if len(retained) != len(group.paths):
                raise FirstShellCalibrationError(
                    "A path group straddles first and higher shells; final paths must "
                    "remain individually parameterized before calibration selection."
                )
            groups.append(group)
    if not groups:
        raise FirstShellCalibrationError(
            "No complete first-shell FEFF contributions remain."
        )
    return groups, diagnostics


@lru_cache(maxsize=1024)
def _ss_geometry_distance(filepath):
    """Recover precision hidden by FEFF's four-decimal printed Reff.

    paths.dat retains the original six-decimal path geometry. Only the matched
    two-leg block is read; spectra, degeneracies and path weights are untouched.
    """
    file = Path(filepath)
    match = re.fullmatch(r"feff(\d+)\.dat", file.name, re.IGNORECASE)
    source = file.parent / "paths.dat"
    if not match or not source.is_file():
        return None
    index = int(match.group(1))
    lines = source.read_text(encoding="utf-8", errors="replace").splitlines()
    pattern = re.compile(rf"\s*{index}\s+2\s+[\d.]+\s+index,")
    for i, line in enumerate(lines):
        if not pattern.match(line):
            continue
        try:
            scatterer = np.asarray([float(v) for v in lines[i + 2].split()[:3]])
            absorber = np.asarray([float(v) for v in lines[i + 3].split()[:3]])
            distance = float(np.linalg.norm(scatterer - absorber))
        except (ValueError, IndexError):
            return None
        return distance if np.isfinite(distance) and distance > 0 else None
    return None


def _assign_complete_neighbors(row, paths, structural_rows):
    """Select a unique full set using chemical identity, precision and capacity.

    A path is either retained at its original integer degeneracy or absent.
    Matching individual indistinguishable neighbors can have permutations;
    distinct feasible path sets remain an explicit ambiguity failure.
    """
    from scipy.optimize import linear_sum_assignment

    rule = FIRST_SHELL_POLICY["structure_rule"]
    by_id = {p.id: p for p in paths}
    distance_audit = {}
    for path in paths:
        geometry = _ss_geometry_distance(path.filepath)
        distance = path.reff if geometry is None else geometry
        if abs(distance - path.reff) > rule["distance_match_tolerance_A"]:
            raise FirstShellCalibrationError(
                f"FEFF Cartesian SS distance disagrees with Reff for {path.id}.",
                {"structural_coordination": structural_rows},
            )
        distance_audit[path.id] = dict(
            distance_A=float(distance),
            source="paths.dat Cartesian geometry" if geometry is not None else "rounded Reff",
            tolerance_A=rule["geometry_distance_tolerance_A"]
            if geometry is not None else rule["rounded_reff_tolerance_A"],
        )
    neighbors = row["neighbors"]
    edges = []
    for neighbor in neighbors:
        matching = {
            path.id for path in paths
            if path.atoms == (neighbor["scatterer"],)
            and abs(path.reff - neighbor["distance_A"]) <= rule["distance_match_tolerance_A"]
            and abs(distance_audit[path.id]["distance_A"] - neighbor["distance_A"])
            <= distance_audit[path.id]["tolerance_A"]
        }
        if not matching:
            raise FirstShellCalibrationError(
                f"First-shell CIF contribution at site {row['site']}, "
                f"{neighbor['scatterer']} {neighbor['distance_A']:.4f} A has "
                "0 matching FEFF SS paths at documented geometric precision; "
                "expand or repair the candidate pool rather than omitting the contribution.",
                {"structural_coordination": structural_rows},
            )
        edges.append(matching)

    matches = {}
    remaining = set(range(len(neighbors)))
    while remaining:
        # Independent distance/chemistry components keep the exact search small.
        component_neighbors = {min(remaining)}
        component_paths = set(edges[min(remaining)])
        while True:
            expanded_neighbors = {
                i for i in remaining if edges[i] & component_paths
            }
            expanded_paths = set().union(*(edges[i] for i in expanded_neighbors))
            if expanded_neighbors == component_neighbors and expanded_paths == component_paths:
                break
            component_neighbors, component_paths = expanded_neighbors, expanded_paths
        indices = sorted(component_neighbors)
        candidates = sorted(component_paths)
        capacities = []
        for path_id in candidates:
            degeneracy = by_id[path_id].degen
            count = int(round(degeneracy))
            if count < 1 or abs(degeneracy - count) > rule["degeneracy_match_tolerance"]:
                raise FirstShellCalibrationError(
                    f"Non-integer FEFF SS degeneracy {degeneracy:g} for {path_id}.",
                    {"structural_coordination": structural_rows},
                )
            capacities.append(count)
        suffix = np.cumsum(capacities[::-1])[::-1].tolist() + [0]
        feasible = []

        def search(offset, selected, capacity):
            if len(feasible) > 1 or capacity > len(indices):
                return
            if capacity + suffix[offset] < len(indices):
                return
            if offset == len(candidates):
                if capacity != len(indices):
                    return
                slots = [path_id for path_id in selected
                         for _ in range(int(round(by_id[path_id].degen)))]
                cost = np.asarray([
                    [0 if path_id in edges[i] else 1 for path_id in slots]
                    for i in indices
                ])
                rows, columns = linear_sum_assignment(cost)
                if np.any(cost[rows, columns]):
                    return
                assignment = {path_id: [] for path_id in selected}
                for local_index, slot_index in zip(rows, columns):
                    assignment[slots[slot_index]].append(neighbors[indices[local_index]])
                feasible.append(assignment)
                return
            search(offset + 1, selected + [candidates[offset]], capacity + capacities[offset])
            search(offset + 1, selected, capacity)

        search(0, [], 0)
        if not feasible:
            raise FirstShellCalibrationError(
                f"FEFF degeneracy disagrees with complete first-shell CIF counts at "
                f"site {row['site']}; no full assignment preserves original degeneracies.",
                {"structural_coordination": structural_rows},
            )
        if len(feasible) > 1:
            raise FirstShellCalibrationError(
                f"Ambiguous complete first-shell FEFF assignment at site {row['site']}: "
                "multiple distinct path sets satisfy geometry and original degeneracies.",
                {"structural_coordination": structural_rows},
            )
        matches.update(feasible[0])
        remaining -= component_neighbors
    return matches, distance_audit


def _theoretical_window(model, groups, settings, kmin, kmax, requested_rmax):
    """Locate phase-shifted peaks with the actual FEFF phase functions."""
    from larch import Group
    from larch.xafs import feffpath, path2chi, xftf

    rule = FIRST_SHELL_POLICY["window_rule"]
    resolution = float(np.pi / (2 * (kmax - kmin)))
    selected_ids = {p.id for g in groups for p in g.paths}
    selected = [p for g in groups for p in g.paths]
    maximum_reff = max(p.reff for p in selected)
    excluded = [
        p
        for g in model.groups
        for p in g.paths
        if p.id not in selected_ids
        and p.reff <= maximum_reff + rule["excluded_path_reff_margin_A"]
    ]
    k = np.arange(0, kmax + settings.dk + rule["kstep_Ainv"], rule["kstep_Ainv"])
    envelopes, rows, r = {}, [], None
    for path in selected + excluded:
        theory = feffpath(
            path.filepath,
            degen=path.degen * path.weight,
            s02=rule["s02"],
            sigma2=rule["sigma2_A2"],
            deltar=rule["deltar_A"],
            e0=rule["e0_eV"],
        )
        path2chi(theory, k=k)
        for weight in settings.kweights:
            ft = Group(k=k, chi=np.asarray(theory.chi))
            xftf(
                ft,
                kmin=kmin,
                kmax=kmax,
                dk=settings.dk,
                kweight=int(weight),
                window=rule["window"],
                rmax_out=8,
            )
            r = np.asarray(ft.r)
            low, high = rule["peak_search_relative_reff_A"]
            mask = (r >= max(0.2, path.reff + low)) & (r <= path.reff + high)
            indices = np.flatnonzero(mask)
            magnitude = np.asarray(ft.chir_mag)
            if not len(indices) or not np.isfinite(magnitude).all():
                raise FirstShellCalibrationError("Invalid unfitted theoretical FT.")
            peak_index = int(indices[np.argmax(magnitude[indices])])
            peak = float(magnitude[peak_index])
            if peak <= 1e-15 or peak_index in (int(indices[0]), int(indices[-1])):
                raise FirstShellCalibrationError(
                    f"Cannot locate an interior theoretical FT peak for {path.id}."
                )
            envelopes[(path.id, int(weight))] = magnitude / peak
            rows.append(
                dict(
                    path_id=path.id,
                    kind=path.kind,
                    kweight=int(weight),
                    selected=path.id in selected_ids,
                    reff_A=path.reff,
                    uncorrected_peak_R_A=float(r[peak_index]),
                )
            )
    first_rows = [row for row in rows if row["selected"]]
    last_peak = max(row["uncorrected_peak_R_A"] for row in first_rows)
    first_peak = min(row["uncorrected_peak_R_A"] for row in first_rows)
    next_rows = [row for row in rows if not row["selected"]]
    next_peak = min((row["uncorrected_peak_R_A"] for row in next_rows), default=None)
    metadata = dict(
        radial_resolution_A=resolution,
        theoretical_path_peaks=rows,
        first_peak_range_A=[first_peak, last_peak],
        next_excluded_peak_A=next_peak,
        method=rule["algorithm"],
        limitation=rule["limitation"],
    )
    if first_peak <= settings.rmin:
        raise FirstShellCalibrationError(
            f"First-shell theoretical peak {first_peak:.3f} A lies outside the "
            f"frozen lower R limit {settings.rmin:.3f} A.",
            metadata,
        )
    lower = last_peak + 0.5 * resolution
    if next_peak is not None:
        if next_peak - last_peak <= resolution:
            raise FirstShellCalibrationError(
                f"First-shell and excluded theoretical peaks cannot be isolated: "
                f"gap={next_peak-last_peak:.3f} A, resolution={resolution:.3f} A. "
                "Higher shells are not added to rescue S02 calibration.",
                metadata,
            )
        upper = next_peak - 0.5 * resolution
        mask = (r >= lower) & (r <= upper)
        indices = np.flatnonzero(mask)
        if not len(indices):
            raise FirstShellCalibrationError(
                "No FT bin separates first and higher peaks.", metadata
            )
        first_envelope = np.sqrt(
            np.mean(
                [
                    envelopes[(row["path_id"], row["kweight"])] ** 2
                    for row in first_rows
                ],
                axis=0,
            )
        )
        nearest_rows = [
            row
            for row in next_rows
            if row["uncorrected_peak_R_A"] <= next_peak + resolution
        ]
        next_envelope = np.sqrt(
            np.mean(
                [
                    envelopes[(row["path_id"], row["kweight"])] ** 2
                    for row in nearest_rows
                ],
                axis=0,
            )
        )
        envelope = first_envelope / max(first_envelope.max(), 1e-15)
        envelope += next_envelope / max(next_envelope.max(), 1e-15)
        automatic = float(r[indices[np.argmin(envelope[indices])]])
    else:
        upper = min(settings.rmax_cap, last_peak + 2 * resolution)
        automatic = upper
    automatic = min(float(settings.rmax_cap), automatic)
    if automatic < lower:
        raise FirstShellCalibrationError(
            "Configured R limit truncates a first-shell peak.", metadata
        )
    chosen = automatic if requested_rmax is None else float(requested_rmax)
    if not np.isfinite(chosen) or not settings.rmin < chosen <= settings.rmax_cap:
        raise FirstShellCalibrationError(
            "Requested first-shell R window exceeds configured limits.", metadata
        )
    if not lower <= chosen <= upper:
        raise FirstShellCalibrationError(
            f"Requested calibration rmax={chosen:.3f} A must lie inside "
            f"[{lower:.3f}, {upper:.3f}] A to retain the complete first shell "
            "and exclude higher-shell peaks.",
            metadata,
        )
    metadata.update(
        automatic_rmax_A=automatic,
        requested_rmax_A=requested_rmax,
        admissible_rmax_A=[lower, upper],
        selected_rmax_A=chosen,
    )
    return chosen, metadata


def restrict_first_shell(model, group, settings, kmin, kmax, requested_rmax=None):
    """Return a complete SS first-shell model, its uncorrected FT limit, and audit.

    Call after common preprocessing and before any method sees the path pool.
    Build the candidate model without path caps or a calibration R-window cap.
    The supplied experimental group is intentionally not used for selection:
    only its already frozen k window enters the theoretical transform.
    """
    if not np.isfinite([kmin, kmax]).all() or kmax - kmin < 3:
        raise FirstShellCalibrationError(
            "Insufficient usable k range for first-shell calibration."
        )
    groups, structural = _select_paths(model)
    required_path_ids = [p.id for g in groups for p in g.paths]
    try:
        rmax, window = _theoretical_window(
            model, groups, settings, float(kmin), float(kmax), requested_rmax
        )
    except FirstShellCalibrationError as error:
        error.metadata = {
            "fit_scope": "first_shell_calibration",
            "calibration_scope": "first_shell",
            "policy": FIRST_SHELL_POLICY,
            "policy_sha256": policy_sha256(),
            "structural_coordination": structural,
            "required_path_ids": required_path_ids,
            "required_group_ids": [g.id for g in groups],
            "excluded_path_ids": [
                p.id
                for g in model.groups
                for p in g.paths
                if p.id not in set(required_path_ids)
            ],
            "window_diagnostics": error.metadata,
        }
        raise
    objective_window = dict(
        kmin=float(kmin),
        kmax=float(kmax),
        rmin=float(settings.rmin),
        rmax=float(rmax),
        kweights=list(settings.kweights),
        dk=float(settings.dk),
    )
    selection = dict(
        policy=FIRST_SHELL_POLICY,
        policy_sha256=policy_sha256(),
        structural_coordination=structural,
        required_path_ids=required_path_ids,
        required_group_ids=[g.id for g in groups],
        excluded_path_ids=[
            p.id
            for g in model.groups
            for p in g.paths
            if p.id not in set(required_path_ids)
        ],
        candidate_path_count=sum(len(g.paths) for g in model.groups),
        selected_path_count=len(required_path_ids),
        objective_window=objective_window,
        window_diagnostics=window,
        preserve_degeneracies=True,
        preserve_site_fractions=True,
    )
    metadata = dict(
        fit_scope="first_shell_calibration",
        calibration_scope="first_shell",
        policy_sha256=policy_sha256(),
        required_path_ids=required_path_ids,
        required_group_ids=[g.id for g in groups],
        calibration_selection=selection,
        objective_window=objective_window,
    )
    warning = (
        "Complete first-coordination-shell S02 calibration: only selected SS "
        "contributions; original CIF degeneracies and site fractions fixed. "
        "Uncorrected FT window is set before fitting from theoretical FEFF peaks."
    )
    filtered = replace(model, groups=groups, warnings=[*model.warnings, warning])
    return filtered, float(rmax), metadata
