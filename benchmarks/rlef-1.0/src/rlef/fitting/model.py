"""CIF/edge identification, content-addressed FEFF cache and physical path groups."""

from dataclasses import dataclass, field, asdict
from pathlib import Path
import hashlib
import json
from functools import lru_cache

from pymatgen.core import Structure
from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
from xraydb import xray_edges
from rlef._engine import feff_io


@dataclass
class PathSpec:
    id: str
    filepath: str
    reff: float
    degen: float
    site: int
    weight: float
    nleg: int
    kind: str
    atoms: tuple
    importance: float
    template_cif: str | None = None


@dataclass
class PathGroup:
    id: str
    paths: list
    kind: str
    atoms: tuple

    @property
    def reff(self):
        weights = [p.weight * p.degen for p in self.paths]
        return sum(p.reff * w for p, w in zip(self.paths, weights)) / sum(weights)

    @property
    def degeneracy(self):
        return sum(p.weight * p.degen for p in self.paths)

    @property
    def importance(self):
        return sum(p.weight * p.importance for p in self.paths)


@dataclass
class FitModel:
    cif: str
    absorber: str
    edge: str
    edge_energy: float
    groups: list
    sites: list
    warnings: list = field(default_factory=list)
    template_sources: list = field(default_factory=list)

    def manifest(self):
        return asdict(self)


def build_template_model(templates, e0, settings, cache_dir, absorber, edge="K", reff_max=None):
    """Combine element-selected SS templates for one local absorbing center.

    CIF degeneracies remain amplitude references, not phase fractions or proof
    of the unknown material's coordination. Distinct paths retain independent
    parameters. Multiple absorber sites in a template require an explicit model
    and are rejected here rather than silently combined.
    """
    from dataclasses import replace
    if not templates or not absorber:
        raise ValueError("Provide scatterer-to-CIF templates and an absorber.")
    groups, sources, identified_edge = [], [], None
    # Filter by chemistry before applying the final pool budget, so irrelevant
    # paths from a prototype cannot displace a requested chemical contribution.
    expanded = replace(settings, pool_cap=100000, group_cap=100000, ms_paths=False)
    for scatterer, cif in templates.items():
        model = build_model(cif, e0, expanded, cache_dir, absorber, edge)
        if len(model.sites) != 1:
            raise ValueError("Path templates must have one inequivalent absorber site.")
        if identified_edge is not None and model.edge != identified_edge:
            raise ValueError("Template absorption edges disagree.")
        identified_edge = model.edge
        selected = []
        for group in model.groups:
            if group.kind != "SS" or group.atoms != (scatterer,):
                continue
            if reff_max is not None and group.reff > reff_max:
                continue
            path = replace(group.paths[0], site=0, weight=1.0,
                           template_cif=str(Path(cif).resolve()))
            selected.append(replace(group, paths=[path]))
        if not selected:
            raise ValueError(f"No {absorber}-{scatterer} SS templates in {cif}.")
        groups.extend(selected)
        sources.append(dict(scatterer=scatterer, cif=str(Path(cif).resolve()),
                            prototype_sites=model.sites, reff_max=reff_max,
                            selected_path_ids=[g.id for g in selected]))
    limit = min(settings.pool_cap, settings.group_cap)
    if len(groups) > limit:
        raise ValueError("Template pool exceeds configured budget; narrow its distance range.")
    groups.sort(key=lambda g: (g.reff, g.kind, g.id))
    return FitModel(
        "; ".join(str(Path(c).resolve()) for c in templates.values()),
        absorber, identified_edge, model.edge_energy, groups,
        [dict(index=0, multiplicity=1, fraction=1.0,
              role="single local absorber; CIFs are path templates, not phases")],
        ["Composite SS path-template model: prototype degeneracies are amplitude "
         "references; no prototype phase fractions or crystal MS paths are used."],
        sources,
    )


def identify_edge(structure, e0, absorber=None, edge="auto"):
    choices = []
    for el in structure.composition.elements:
        if absorber and el.symbol != absorber:
            continue
        for name, data in xray_edges(el.symbol).items():
            if name not in ("K", "L1", "L2", "L3") or (edge != "auto" and name != edge):
                continue
            choices.append((abs(data.energy - e0), el.symbol, name, data.energy))
    choices.sort()
    if not choices or choices[0][0] > 100:
        raise ValueError(
            f"No absorption edge in CIF consistent with E0={e0:.1f} eV; check input/absorber/edge."
        )
    if len(choices) > 1 and choices[1][0] - choices[0][0] < 15 and absorber is None:
        raise ValueError("Ambiguous absorber; supply --absorber explicitly.")
    _, symbol, name, energy = choices[0]
    return symbol, name, float(energy)


@lru_cache(maxsize=1)
def _engine_digest():
    p = Path(feff_io.find_feff6l())
    return hashlib.sha256(p.read_bytes()).hexdigest()


def cache_key(cif_bytes, site, edge, radius):
    settings = json.dumps(
        dict(schema=2, site=site, edge=edge, radius=radius, engine=_engine_digest()),
        sort_keys=True,
    ).encode()
    return hashlib.sha256(cif_bytes + settings).hexdigest()[:20]


def group_paths(paths, tolerance):
    groups = []
    for p in sorted(paths, key=lambda p: (p.kind, p.atoms, p.reff, p.id)):
        match = next(
            (
                g
                for g in reversed(groups)
                if g.kind == p.kind
                and g.atoms == p.atoms
                and max(abs(p.reff - q.reff) for q in g.paths) <= tolerance
            ),
            None,
        )
        if match is None:
            groups.append(PathGroup("", [p], p.kind, p.atoms))
        else:
            match.paths.append(p)
    for g in groups:
        g.id = (
            "g_"
            + hashlib.sha256("|".join(p.id for p in g.paths).encode()).hexdigest()[:10]
        )
    return sorted(groups, key=lambda g: (g.reff, g.kind, g.id))


def build_model(
    cif_path, e0, settings, cache_dir, absorber=None, edge="auto", site=None
):
    cif = Path(cif_path).resolve()
    structure = Structure.from_file(cif)
    structure.remove_oxidation_states()
    if not structure.is_ordered:
        raise ValueError(
            "Disordered CIF sites require an explicit ordered structural model."
        )
    absorber, edge, edge_energy = identify_edge(structure, e0, absorber, edge)
    equivalent = (
        SpacegroupAnalyzer(structure, symprec=0.01)
        .get_symmetrized_structure()
        .equivalent_indices
    )
    absorption_sites = [
        indices
        for indices in equivalent
        if structure[indices[0]].specie.symbol == absorber
    ]
    total = sum(len(indices) for indices in absorption_sites)
    if site is not None:
        if (
            site < 0
            or site >= len(structure)
            or structure[site].specie.symbol != absorber
        ):
            raise ValueError("Requested site is not a valid absorbing-atom index.")
        absorption_sites, total = [[site]], 1
    paths, sites, messages = [], [], []
    for indices in absorption_sites:
        i = indices[0]
        weight = len(indices) / total
        key = cache_key(cif.read_bytes(), i, edge, settings.cluster_radius)
        work = Path(cache_dir) / key
        marker = work / "complete.json"
        print(
            f"[FEFF] {absorber} {edge}, site {i}, weight={weight:.4f}, cache={'hit' if marker.exists() else 'miss'}",
            flush=True,
        )
        if marker.is_file():
            parsed = feff_io.read_feff_paths(work, log_fn=lambda *a: None)
            if not parsed:
                raise ValueError(f"Empty FEFF cache: {work}")
        else:
            feff_io.cif_to_feff_inp(str(cif), work, i, edge, settings.cluster_radius)
            parsed = feff_io.run_feff(work, source=cif.stem, log_fn=lambda *a: None)
            if not parsed:
                raise ValueError(f"FEFF returned no paths for site {i}.")
            marker.write_text(
                json.dumps(dict(key=key, site=i, engine=_engine_digest())),
                encoding="utf-8",
            )
        sites.append(
            dict(index=i, multiplicity=len(indices), fraction=weight, cache=str(work))
        )
        for p in parsed:
            if p.reff > settings.rmax_cap + 0.7 or (
                p.type == "MS" and (not settings.ms_paths or p.amp_ratio < 2.0)
            ):
                continue
            atoms = tuple(sorted(str(a[0]) for a in p.geom[1:]))
            paths.append(
                PathSpec(
                    f"{key}:s{i}:{p.filename}",
                    p.filepath,
                    p.reff,
                    p.degen,
                    i,
                    weight,
                    p.nleg,
                    p.type,
                    atoms,
                    p.amp_ratio,
                )
            )
    # Each retained FEFF path receives its own a, dR, sigma2 and dE0. Keeping the
    # PathGroup container preserves the selection/report API; each now has one path.
    groups = [
        PathGroup(
            "p_" + hashlib.sha256(p.id.encode()).hexdigest()[:10], [p], p.kind, p.atoms
        )
        for p in paths
    ]
    # Retain whole groups so a cap never silently removes one site's contribution.
    ranked = sorted(
        groups,
        key=lambda g: (
            0 if g.kind == "SS" and g.reff < 3.0 else 1,
            -g.importance,
            g.reff,
        ),
    )
    keep, count = [], 0
    for g in ranked:
        if len(keep) < settings.group_cap and count + len(g.paths) <= settings.pool_cap:
            keep.append(g)
            count += len(g.paths)
    if len(keep) < len(groups):
        messages.append(
            f"Path pool capped: retained {len(keep)}/{len(groups)} complete groups; inspect model.json."
        )
    if not any(g.kind == "SS" for g in keep):
        raise ValueError("No single-scattering group in the FEFF pool.")
    keep.sort(key=lambda g: (g.reff, g.kind, g.id))
    print(
        f"[model] {len(sites)} absorber sites, {count} paths, {len(keep)} parameter groups",
        flush=True,
    )
    return FitModel(str(cif), absorber, edge, edge_energy, keep, sites, messages)
