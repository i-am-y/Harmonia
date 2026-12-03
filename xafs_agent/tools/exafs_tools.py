"""EXAFS analysis tools for SynchroAgent — REAL fitting via Larch/FEFF.

This module replaces the earlier "illustrative sine formula" with a genuine
FEFF path-based EXAFS fitting pipeline built on xraylarch:

    CIF  --structure2feffinp-->  feff.inp  --feff8l-->  feffNNNN.dat (paths)
    raw  --read/autobk-->  chi(k)  --feffit_transform/dataset/feffit-->  N, R, sigma2

Three LangChain @tools are exposed:

- ``list_exafs_paths``  : CIF -> FEFF scattering paths, aggregated by
  (absorber-backscatterer @ R), so the LLM can pick a fitting R-window.
- ``fit_exafs``         : real feffit fit over an R-window -> bond length,
  coordination number, Debye-Waller factor, R-factor, reduced chi^2, errors.
- ``read_xas_edge``     : no-CIF fallback -> XANES edge position / white-line
  qualitative summary only (explicitly NOT a quantitative fit).

Design decisions (confirmed with user):
- Path selection is by R-window (auto-include single-scattering paths in range).
- Standard 4 parameters per shell: N (via s02), dR, sigma2, shared dE0.
- Without a CIF, no quantitative fit is attempted — XANES qualitative only.

All heavy work runs inside a per-sample cached FEFF working directory so
``list_exafs_paths`` and ``fit_exafs`` do not recompute FEFF twice.
"""

from __future__ import annotations

import glob
import hashlib
import json
import os
import shutil
import tempfile
import threading
import warnings
from collections import Counter, OrderedDict
from contextlib import contextmanager

import numpy as np
from langchain.tools import tool
from pydantic import BaseModel, Field

from .artifacts import new_attempt, save_json
from .uncertainty import (calibration_covariance, coordination_uncertainty,
                          nonnegative_finite)
from .modeling import current_settings, group_paths, describe_model, parameter_diagnostics

# Larch emits a pymatgen DeprecationWarning inside structure2feffinp; harmless.
warnings.filterwarnings("ignore", message=".*dict interface is deprecated.*")

# Bounded LRU cache of FEFF working directories keyed by
# (cif_hash, absorber, edge, cluster). FEFF runs are expensive, so repeated
# calls with the same structure reuse the computed paths instead of
# recomputing them. The cache is capped so a long-lived server process cannot
# leak unbounded temp directories over many samples (#42); evicted entries are
# removed from disk. Access is locked: the server runs analyses concurrently.
_FEFF_CACHE: "OrderedDict[str, str]" = OrderedDict()
_FEFF_CACHE_MAX = 16
_FEFF_CACHE_LOCK = threading.Lock()


def _cache_get(key: str):
    """Return the cached FEFF working dir for ``key``, or None."""
    with _FEFF_CACHE_LOCK:
        cached = _FEFF_CACHE.get(key)
        if cached is not None:
            _FEFF_CACHE.move_to_end(key)
        return cached


def _cache_put(key: str, work: str) -> None:
    """Store ``work`` under ``key``; evict the least-recently-used entry.

    Eviction deletes the evicted FEFF working directory from disk. A directory
    in active use cannot be evicted in practice: any dir just read was moved
    to the most-recent end, and eviction only starts beyond 16 distinct
    (cif, absorber, edge, cluster) inputs.
    """
    with _FEFF_CACHE_LOCK:
        if key in _FEFF_CACHE:
            _FEFF_CACHE.move_to_end(key)
            return
        _FEFF_CACHE[key] = work
        _FEFF_CACHE.move_to_end(key)
        while len(_FEFF_CACHE) > _FEFF_CACHE_MAX:
            _old_key, old_dir = _FEFF_CACHE.popitem(last=False)
            shutil.rmtree(old_dir, ignore_errors=True)


# ---------------------------------------------------------------------------
# Pydantic tool-input schemas
# ---------------------------------------------------------------------------
class ListPathsInput(BaseModel):
    cif_path: str = Field(description="Absolute path to the uploaded CIF structure file")
    absorber: str = Field(
        description="Absorbing element symbol, e.g. 'Cu', 'Co', 'Fe', 'Ni', 'U'"
    )
    edge: str = Field(default="K", description="Absorption edge: 'K', 'L3', 'L2', 'L1'")
    r_max: float = Field(
        default=4.0,
        description="Max path half-length R (Angstrom) to report; paths beyond this are omitted",
    )


class FitExafsInput(BaseModel):
    exafs_path: str = Field(description="Absolute path to the raw EXAFS data file (mu(E) or chi(k))")
    cif_path: str = Field(description="Absolute path to the CIF structure file (provides FEFF paths)")
    absorber: str = Field(description="Absorbing element symbol, e.g. 'Cu'")
    edge: str = Field(default="K", description="Absorption edge: 'K', 'L3', ...")
    rmin: float = Field(default=1.0, description="R-space fit window lower bound (Angstrom)")
    rmax: float = Field(default=3.0, description="R-space fit window upper bound (Angstrom)")
    kmin: float = Field(default=2.0, description="k-range lower bound for Fourier transform (Ang^-1)")
    kmax: float = Field(default=12.0, description="k-range upper bound for Fourier transform (Ang^-1)")
    kweight: int = Field(default=2, description="k-weighting for the transform (1, 2, or 3)")
    rbkg: float = Field(default=0.8, description="Background spline R cutoff for autobk (Angstrom). Should be below first-shell R minus ~0.5")
    energy_col: int = Field(default=0, description="Column index for energy/k in the data file (0-based)")
    mu_col: int = Field(default=-1, description="Column index for mu(E)/chi(k). -1 = auto-detect")
    mu_mode: str = Field(default="direct", description="Data processing mode: 'direct' (use mu column as-is), 'trans' (compute ln(I0/It)), 'fluo' (compute If/I0)")
    i0_col: int = Field(default=1, description="Column index for I0 (incident intensity). Used when mu_mode='trans' or 'fluo'")
    it_col: int = Field(default=2, description="Column index for It (transmitted) or If (fluorescence). Used when mu_mode='trans' or 'fluo'")
    foil_path: str = Field(default="", description="Optional reference-foil data file. If given, S0^2 is measured from the foil (N fixed by crystal degeneracy) and transferred to the sample, so the sample coordination number becomes an independently fitted value with an error bar.")
    foil_mu_col: int = Field(default=-1, description="Column index for the foil's mu(E). -1 = auto-detect (foils are usually transmission).")
    foil_cif_path: str = Field(default="", description="Optional CIF for the foil. If omitted, a bundled FCC/BCC metal CIF for the absorber is used.")
    s02_override: float = Field(default=0.0, description="Manually fix S0^2 to this value (e.g. 0.9). Overrides foil measurement. 0 = not set. When set (or foil given), coordination number N is floated independently.")


class ReadEdgeInput(BaseModel):
    exafs_path: str = Field(description="Absolute path to the raw XAS/XANES data file (mu(E))")
    absorber: str = Field(default="", description="Absorbing element symbol, if known")
    energy_col: int = Field(default=0, description="Column index for energy in the data file (0-based)")
    mu_col: int = Field(default=-1, description="Column index for mu(E). -1 = auto-detect")
    mu_mode: str = Field(default="direct", description="Data processing mode: 'direct' (use mu column as-is), 'trans' (compute ln(I0/It)), 'fluo' (compute If/I0)")
    i0_col: int = Field(default=1, description="Column index for I0 (incident intensity). Used when mu_mode='trans' or 'fluo'")
    it_col: int = Field(default=2, description="Column index for It (transmitted) or If (fluorescence). Used when mu_mode='trans' or 'fluo'")


# ---------------------------------------------------------------------------
# Provenance labelling
# ---------------------------------------------------------------------------
# Every number this tool returns is one of four very different things, and
# collapsing them into one flat dict is how a derived quantity ends up quoted as
# a measurement. The commonest real failure: in DEFAULT mode the coordination
# number is NOT a fitted variable — it is `degeneracy * amp / 0.9`, i.e. the
# floated amplitude rescaled by an assumed S0^2. It has no error bar and it is
# fully correlated with S0^2. Labelling it inline makes that structurally
# visible to any consumer (LLM, report renderer, human) without having to read
# the prose in `note`.
PROVENANCE_LEGEND = {
    "fitted": "a free variable of the least-squares fit; the quoted 1-sigma "
              "error bar is meaningful",
    "derived": "computed algebraically from a fitted variable plus an "
               "assumption; has no independent error bar and inherits the "
               "assumption's bias",
    "assumed": "held fixed at an input value; not measured by this fit",
    "reference": "taken from the input CIF, not from the data at all",
}


def _shell_provenance(two_step: bool) -> dict:
    """Per-quantity provenance for one shell of the fit output."""
    return {
        "bond_length_fit": "fitted",
        "delta_R": "fitted",
        "sigma2": "fitted",
        "R_eff_crystal": "reference",
        "crystal_degeneracy": "reference",
        "coordination_number": "fitted" if two_step else "derived",
    }


def _top_provenance(two_step: bool, s02_method: str) -> dict:
    """Per-quantity provenance for the top-level fit output."""
    return {
        "delta_E0_eV": "fitted",
        "amplitude_S02": (
            "assumed" if s02_method == "manual_override"
            else "calibrated" if s02_method == "reference_foil"
            else "fitted"
        ),
        "coordination_number": "fitted" if two_step else "derived",
        "bond_length": "fitted",
        "sigma2": "fitted",
    }


def _quantity_notes(two_step: bool, s02_method: str) -> dict:
    """Machine-readable caveats keyed by quantity name."""
    notes = {
        "bond_length": "R = R_eff(CIF) + dR. This is the most robust output of "
                       "an EXAFS fit; quotable when |dR| stays inside the "
                       "resolution limit pi/(2*dk).",
    }
    if two_step:
        notes["coordination_number"] = (
            f"N = crystal_degeneracy * nfrac, where nfrac is a floated "
            f"variable and S0^2 was held fixed ({s02_method}). N is therefore "
            "fitted conditional on S0^2 and the shared per-element occupancy. "
            "Errors are separated into conditional, calibration and combined "
            "standard uncertainties; a missing combined error is UNKNOWN."
        )
        notes["amplitude_S02"] = (
            "S0^2 was NOT fitted here; it was fixed so that N could float. Its "
            "own uncertainty is propagated into N by a first-order 1/S0^2 "
            "approximation assuming independent foil/sample measurements. "
            "Model and data-reduction systematics are not included."
        )
    else:
        notes["coordination_number"] = (
            "N = crystal_degeneracy * amp / 0.9. `amp` is the single floated "
            "amplitude and 0.9 is an ASSUMED S0^2, so N is a rescaled "
            "amplitude, not a measured coordination number: it carries no "
            "error bar, it is fully correlated with S0^2, and if the true S0^2 "
            "differs from 0.9 every N scales by the same factor. Do not quote "
            "it as a coordination number. To measure N, supply `foil_path` so "
            "S0^2 is calibrated and N floats independently."
        )
        notes["amplitude_S02"] = (
            "The floated `amp` is not a pure S0^2 — it absorbs both S0^2 and "
            "any deviation of the true occupancy from the crystallographic "
            "degeneracy. It is also correlated with sigma2, so an amplitude "
            "pulled low can show up as an artificially small Debye-Waller "
            "factor."
        )
    notes["sigma2"] = (
        "Debye-Waller factor, fitted. Shared across near-degenerate paths of "
        "the same backscatterer to keep the fit well-conditioned, so a split "
        "shell reports one sigma2 for both sub-shells. Correlated with the "
        "amplitude."
    )
    return notes


# ---------------------------------------------------------------------------
# Internal helpers
# ---------------------------------------------------------------------------
def _cache_key(cif_path: str, absorber: str, edge: str, cluster: float) -> str:
    try:
        with open(cif_path, "rb") as fh:
            h = hashlib.md5(fh.read()).hexdigest()[:12]
    except OSError:
        h = "nofile"
    return f"{h}:{absorber}:{edge}:{cluster:.1f}"


# Light elements that are ligands/framework, never the X-ray absorber of interest.
_LIGHT_LIGANDS = {"H", "He", "Li", "Be", "B", "C", "N", "O", "F", "Ne"}

# Atomic numbers for a readable "pick the heaviest metal" fallback without pulling
# in a periodic-table dependency. Covers the common absorbers; unknown symbols
# sort last (treated as very heavy) so they are still preferred over ligands.
_Z = {
    "Na": 11, "Mg": 12, "Al": 13, "Si": 14, "P": 15, "S": 16, "Cl": 17, "K": 19,
    "Ca": 20, "Sc": 21, "Ti": 22, "V": 23, "Cr": 24, "Mn": 25, "Fe": 26,
    "Co": 27, "Ni": 28, "Cu": 29, "Zn": 30, "Ga": 31, "Ge": 32, "As": 33,
    "Se": 34, "Br": 35, "Rb": 37, "Sr": 38, "Y": 39, "Zr": 40, "Nb": 41,
    "Mo": 42, "Ru": 44, "Rh": 45, "Pd": 46, "Ag": 47, "Cd": 48, "In": 49,
    "Sn": 50, "Sb": 51, "Te": 52, "I": 53, "Cs": 55, "Ba": 56, "La": 57,
    "Ce": 58, "Nd": 60, "Sm": 62, "Eu": 63, "Gd": 64, "W": 74, "Re": 75,
    "Os": 76, "Ir": 77, "Pt": 78, "Au": 79, "Hg": 80, "Pb": 82, "Bi": 83,
    "Th": 90, "U": 92,
}


def _symbols_in_cif(cif_path: str) -> list[str]:
    """Return the distinct element symbols present in a CIF (best effort).

    Strips oxidation-state / isotope suffixes ('Fe3+' -> 'Fe', 'O2-' -> 'O').
    Reads the _atom_site_type_symbol / label columns; falls back to a regex
    over the whole file if the loop cannot be parsed.
    """
    import re

    def _clean(tok: str) -> str:
        m = re.match(r"([A-Z][a-z]?)", tok)
        return m.group(1) if m else ""

    symbols: list[str] = []
    try:
        with open(cif_path, "r", encoding="utf-8", errors="ignore") as fh:
            lines = fh.readlines()
    except OSError:
        return symbols

    # Prefer the _atom_type_symbol block, which lists elements explicitly.
    in_type_loop = False
    for ln in lines:
        s = ln.strip()
        if s.startswith("_atom_type_symbol"):
            in_type_loop = True
            continue
        if in_type_loop:
            if s.startswith("_") or s.startswith("loop_") or not s:
                if s.startswith("loop_") or (s.startswith("_") and symbols):
                    break
                continue
            sym = _clean(s.split()[0])
            if sym:
                symbols.append(sym)
    # dedupe preserving order
    seen = set()
    out = [x for x in symbols if not (x in seen or seen.add(x))]
    if out:
        return out

    # Fallback: chemical formula sum, then any capitalized element-like tokens.
    for ln in lines:
        if "_chemical_formula_sum" in ln:
            for tok in re.findall(r"[A-Z][a-z]?", ln.split("sum")[-1]):
                if tok not in seen:
                    seen.add(tok); out.append(tok)
            if out:
                return out
    return out


def infer_absorber_from_cif(cif_path: str) -> str:
    """Guess the X-ray absorber element from a CIF when the user left it blank.

    Picks the heaviest non-ligand element (absorbers are metals, not O/N/C).
    Returns '' if nothing sensible can be determined.
    """
    syms = _symbols_in_cif(cif_path)
    metals = [s for s in syms if s not in _LIGHT_LIGANDS]
    pool = metals or syms
    if not pool:
        return ""
    # Prefer highest atomic number; unknown symbols sort as very heavy (999).
    return max(pool, key=lambda s: _Z.get(s, 999))


def _run_feff(cif_path: str, absorber: str, edge: str, cluster_size: float = 6.0) -> str:
    """Run CIF -> feff.inp -> feff8l, returning the FEFF working directory.

    Cached per (cif, absorber, edge, cluster) so repeated calls are cheap.
    Raises RuntimeError with a readable message on failure.
    """
    key = _cache_key(cif_path, absorber, edge, cluster_size)
    cached = _cache_get(key)
    if cached and glob.glob(os.path.join(cached, "feff*.dat")):
        return cached

    if not os.path.isfile(cif_path):
        raise RuntimeError(f"CIF file not found: {cif_path}")

    try:
        from larch.xrd.structure2feff import structure2feffinp
        from larch.xafs import feff8l
    except ImportError as exc:  # pragma: no cover - environment guard
        raise RuntimeError(
            "xraylarch is not installed. Install with `pip install xraylarch`."
        ) from exc

    with open(cif_path, "r", encoding="utf-8", errors="ignore") as fh:
        cif_text = fh.read()

    work = tempfile.mkdtemp(prefix="synchro_feff_")
    try:
        try:
            feffinp = structure2feffinp(
                cif_text, absorber=absorber, edge=edge,
                cluster_size=cluster_size, fmt="cif",
            )
        except Exception as exc:
            raise RuntimeError(
                f"Failed to build FEFF input from CIF (absorber={absorber}, edge={edge}): "
                f"{type(exc).__name__}: {exc}"
            ) from exc

        inp_path = os.path.join(work, "feff.inp")
        with open(inp_path, "w", encoding="utf-8") as fh:
            fh.write(feffinp)

        try:
            feff8l(feffinp=inp_path, folder=work, verbose=False)
        except Exception as exc:
            raise RuntimeError(f"feff8l failed: {type(exc).__name__}: {exc}") from exc

        if not glob.glob(os.path.join(work, "feff*.dat")):
            raise RuntimeError("feff8l produced no path files.")

        _cache_put(key, work)
        return work
    except Exception:
        # Any failure between mkdtemp and cache registration leaves a partial
        # FEFF directory behind — remove it so failed fits cannot leak temp
        # dirs over a long-lived server process (#42). The original error
        # (RuntimeError with the user-facing message) is re-raised unchanged.
        shutil.rmtree(work, ignore_errors=True)
        raise


def _backscatterer_of(path_obj) -> str:
    """Best-effort backscatterer element for a single-scattering path label.

    feffpath geometry gives atomic coordinates; the last atom before the
    absorber return is the scatterer. We fall back to the path label text.
    """
    try:
        geom = getattr(path_obj, "geom", None)
        if geom:
            # geom is a list of (symbol, iz, ipot, x, y, z); [0] is absorber
            # for a single-scattering path, [1] is the backscatterer.
            if len(geom) >= 2:
                return str(geom[1][0])
    except Exception:
        pass
    return "?"


def _load_feffpaths(work: str):
    """Load all feffNNNN.dat as feffpath objects, sorted by reff."""
    from larch.xafs import feffpath

    files = sorted(glob.glob(os.path.join(work, "feff*.dat")))
    paths = []
    for f in files:
        try:
            fp = feffpath(f)
            paths.append((f, fp))
        except Exception:
            continue
    paths.sort(key=lambda t: t[1].reff)
    return paths


def _nlegs(path_obj) -> int:
    for attr in ("nleg", "nlegs"):
        v = getattr(path_obj, attr, None)
        if v:
            try:
                return int(v)
            except (TypeError, ValueError):
                pass
    # geom length - 1 return leg; single scattering has geom of len 3 (abs-scat-abs)
    geom = getattr(path_obj, "geom", None)
    if geom:
        return max(2, len(geom) - 1)
    return 2


def _plot_fit(dset, absorber: str, edge: str, rmin: float, rmax: float,
              kmin: float, kmax: float, kweight: int, r_factor: float,
              output_dir: str) -> str:
    """Generate k-space (back-FT filtered) + R-space fit comparison plot.

    k-space panel uses the back-Fourier-transformed signal (chiq_re) so that
    only the contribution from the fit R-window is compared — this gives a
    proper apple-to-apple visual comparison for partial-shell fits.

    Returns the absolute path to the saved image file.
    """
    import matplotlib
    matplotlib.use("Agg")
    import matplotlib.pyplot as plt

    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(9, 3.5), dpi=130)
    fig.patch.set_facecolor("#0d1117")
    for ax in (ax1, ax2):
        ax.set_facecolor("#161b22")
        ax.tick_params(colors="#7d8590", labelsize=7)
        for spine in ax.spines.values():
            spine.set_color("#30363d")
        ax.xaxis.label.set_color("#e6edf3")
        ax.yaxis.label.set_color("#e6edf3")
        ax.title.set_color("#e6edf3")

    # k-space: plot raw k^w · χ(k) for data and model (matches Athena view)
    # This shows the FULL unfiltered signal — what users expect from k-space.
    k_data = np.array(dset.data.k)
    k_model = np.array(dset.model.k)
    chi_data = np.array(dset.data.chi) * k_data ** kweight
    chi_model = np.array(dset.model.chi) * k_model ** kweight
    ax1.plot(k_data, chi_data, color="#58a6ff", lw=1.2, label="Exp")
    ax1.plot(k_model, chi_model, color="#3fb950", lw=1.2, ls="--", label="FEFF fit")
    ax1.axhline(0, color="#30363d", lw=0.5)
    ax1.axvline(kmin, color="#d2991d", lw=0.6, ls=":", alpha=0.6)
    ax1.axvline(kmax, color="#d2991d", lw=0.6, ls=":", alpha=0.6)
    ax1.set_xlabel(r"k ($\AA^{-1}$)", fontsize=8)
    kw_label = {1: "k", 2: "k²", 3: "k³"}.get(kweight, f"k^{kweight}")
    ax1.set_ylabel(f"{kw_label}·χ(k) (Å⁻{kweight})", fontsize=8)
    ax1.set_title(f"{absorber} {edge}-edge  k-space", fontsize=9)
    ax1.legend(fontsize=7, framealpha=0.3, loc="upper right")
    ax1.set_xlim(0, kmax + 1)

    # R-space: magnitude |chi(R)|
    r_data = np.array(dset.data.r)
    r_model = np.array(dset.model.r)
    chir_mag_data = np.array(dset.data.chir_mag)
    chir_mag_model = np.array(dset.model.chir_mag)
    ax2.plot(r_data, chir_mag_data, color="#58a6ff", lw=1.2, label="Exp |χ(R)|")
    ax2.plot(r_model, chir_mag_model, color="#3fb950", lw=1.2, ls="--", label="FEFF fit")
    ax2.axvspan(rmin, rmax, alpha=0.08, color="#d2991d", label=f"Fit window [{rmin}–{rmax}]Å")
    ax2.set_xlabel(r"R ($\AA$)", fontsize=8)
    ax2.set_ylabel("|χ(R)|", fontsize=8)
    ax2.set_title(f"{absorber} {edge}-edge  R-space", fontsize=9)
    ax2.legend(fontsize=7, framealpha=0.3, loc="upper right")
    ax2.set_xlim(0, min(rmax + 2.0, 6.0))

    fig.suptitle(f"EXAFS Fit — R-factor = {r_factor:.5f}", fontsize=9.5,
                 color="#3fb950", y=0.98)
    fig.tight_layout(rect=[0, 0, 1, 0.95])

    out_path = os.path.join(output_dir, f"exafs_fit_{absorber}_{edge}.png")
    fig.savefig(out_path, bbox_inches="tight", facecolor=fig.get_facecolor())
    plt.close(fig)
    return out_path


def _save_fit_data(dset, absorber: str, edge: str, kweight: int,
                   rmin: float, rmax: float, kmin: float, kmax: float,
                   r_factor: float, output_dir: str) -> str:
    """Save fit arrays to a tab-separated text file for Origin import.

    Two blocks: R-space (R, |chi(R)|_exp, |chi(R)|_fit) and
    k-space (k, k^w·chi(k)_exp, k^w·chi(k)_fit).
    Returns the absolute path to the saved .txt file.
    """
    # k-space: raw k^w · χ(k) — same as Athena view
    k_data = np.array(dset.data.k)
    k_model = np.array(dset.model.k)
    chik_data = np.array(dset.data.chi) * k_data ** kweight
    chik_model = np.array(dset.model.chi) * k_model ** kweight

    r_data = np.array(dset.data.r)
    r_model = np.array(dset.model.r)
    chir_mag_data = np.array(dset.data.chir_mag)
    chir_mag_model = np.array(dset.model.chir_mag)

    out_path = os.path.join(output_dir, f"exafs_fit_{absorber}_{edge}_data.txt")
    with open(out_path, "w", encoding="utf-8") as f:
        f.write(f"# EXAFS Fit Data Export — {absorber} {edge}-edge\n")
        f.write(f"# R-factor = {r_factor:.5f}, k-weight = {kweight}\n")
        f.write(f"# k-window = [{kmin}, {kmax}] Å⁻¹, R-window = [{rmin}, {rmax}] Å\n")
        f.write(f"# Generated by SynchroAgent fit_exafs\n")
        f.write("#\n")
        f.write("# === R-space |chi(R)| ===\n")
        f.write("# R(Å)\tExp_|chi(R)|\tFit_|chi(R)|\n")
        n_r = min(len(r_data), len(r_model), len(chir_mag_data), len(chir_mag_model))
        for i in range(n_r):
            f.write(f"{r_data[i]:.5f}\t{chir_mag_data[i]:.7g}\t{chir_mag_model[i]:.7g}\n")
        f.write("#\n")
        f.write(f"# === k-space (k^{kweight}·χ(k)) ===\n")
        f.write("# k(Å⁻¹)\tExp_kw_chi\tFit_kw_chi\n")
        n_k = min(len(k_data), len(k_model), len(chik_data), len(chik_model))
        for i in range(n_k):
            f.write(f"{k_data[i]:.5f}\t{chik_data[i]:.7g}\t{chik_model[i]:.7g}\n")
    return out_path


@contextmanager
def _expr_params_as_numeric(pars):
    """Temporarily replace ``expr``-constrained params with their numeric value.

    In the two-step foil workflow the per-element amplitude is an expression
    param, e.g. ``amp_j = param(expr="0.68 * nfrac_j")``. Larch only wires up
    the expression evaluator (asteval) *inside* ``feffit``; before the fit runs
    such a param reports ``value == -inf``. Evaluating the model at that state
    poisons the whole FEFF sum, so the initial-frame capture came out all-NaN.

    The expression strings are constructed by this module itself and are always
    of the form ``"<float> * <plain_param_name>"``, so we can evaluate them here
    against the plain params' initial values, swap the numeric result in for the
    duration of the frame capture, then restore the original expressions. Only
    the frame capture uses this; the real ``feffit`` still sees the exprs.
    """
    # numeric environment from the non-expr params (init_value if present)
    env = {}
    exprs = {}
    for name in dir(pars):
        if name.startswith("_"):
            continue
        obj = getattr(pars, name)
        if not (hasattr(obj, "value") and hasattr(obj, "name")):
            continue
        if getattr(obj, "expr", None):
            exprs[name] = obj
        else:
            init = getattr(obj, "init_value", None)
            env[name] = init if init is not None else obj.value

    saved = {}  # name -> (original_expr, original_value)
    try:
        for name, obj in exprs.items():
            original_expr = obj.expr
            try:
                # expr is our own "<float> * <param>" — no builtins needed.
                numeric = eval(original_expr, {"__builtins__": {}}, env)
            except Exception:
                # Unknown expression shape: leave it alone rather than guess.
                continue
            saved[name] = (original_expr, obj.value)
            obj.expr = None
            obj.value = numeric
        yield
    finally:
        for name, (original_expr, original_value) in saved.items():
            obj = getattr(pars, name)
            obj.expr = original_expr
            obj.value = original_value


def _capture_model_frame(dset, pars, kmin, kmax, kweight, rmin, rmax):
    """Evaluate the current model curve for the given parameter values.

    Returns a dict of down-sampled arrays (k, chiq_re·k^w in the fit window;
    R, |chi(R)|) describing ONE frame of the fit. Called with the initial guess
    params (before feffit) to get the starting frame, and reused on the fitted
    dataset for the final frame. This is what makes the animation *real*: both
    endpoints are genuine FEFF model evaluations, not synthetic sine waves.
    """
    from larch.xafs import xftf, xftr

    # Expression-constrained params (two-step foil amp_j) are still -inf before
    # feffit runs; materialize them to numbers so the initial frame is finite.
    with _expr_params_as_numeric(pars):
        # prepare_fit + _residual populate dset.model.chi at the current params
        dset.prepare_fit(pars)
        dset._residual(pars)
        m = dset.model
        # back-FT the model chi(k) through the same window to get filtered q + R
        xftf(m.k, m.chi, group=m, kmin=kmin, kmax=kmax, kweight=kweight,
             window="hanning")
        xftr(m.r, m.chir, group=m, rmin=rmin, rmax=rmax)
        return _frame_arrays(m, kweight)


def _frame_arrays(grp, kweight, n_k=120, n_r=120):
    """Down-sample a model/data Larch group into compact k- and R-space arrays.

    k-space uses raw k^w · χ(k) to match the Athena view;
    R-space uses |chi(R)|. Down-sampled to keep the JSON payload small
    enough to ship many animation frames to the browser.
    """
    k = np.asarray(grp.k)
    chik = np.asarray(grp.chi) * k ** kweight
    r = np.asarray(grp.r)
    chir = np.asarray(grp.chir_mag)

    def _ds(x, n):
        if len(x) <= n:
            return x
        idx = np.linspace(0, len(x) - 1, n).astype(int)
        return x[idx]

    return {
        "q": [round(float(v), 4) for v in _ds(k, n_k)],
        "chiq": [round(float(v), 5) for v in _ds(chik, n_k)],
        "r": [round(float(v), 4) for v in _ds(r, n_r)],
        "chir": [round(float(v), 5) for v in _ds(chir, n_r)],
    }


from ..science.reader import read_xas_group as _read_xas_group


# ---------------------------------------------------------------------------
# Tool 1 — list scattering paths from CIF
# ---------------------------------------------------------------------------
@tool("list_exafs_paths", args_schema=ListPathsInput)
def list_exafs_paths(cif_path: str, absorber: str, edge: str = "K", r_max: float = 4.0) -> str:
    """List FEFF scattering paths from a CIF, aggregated by shell.

    Runs CIF -> feff.inp -> feff8l and returns single-scattering shells
    (absorber-backscatterer @ R, with degeneracy) up to r_max. Use the
    returned shells to choose an R-window for `fit_exafs`.
    """
    try:
        work = _run_feff(cif_path, absorber, edge, cluster_size=max(6.0, r_max + 2.0))
    except RuntimeError as exc:
        return json.dumps({"error": str(exc)}, ensure_ascii=False)

    paths = _load_feffpaths(work)
    shells = []
    for fname, fp in paths:
        reff = float(fp.reff)
        if reff > r_max:
            continue
        nleg = _nlegs(fp)
        kind = "single" if nleg <= 2 else "multiple"
        shells.append({
            "path_file": os.path.basename(fname),
            "R_eff": round(reff, 3),
            "backscatterer": _backscatterer_of(fp),
            "degeneracy": round(float(fp.degen), 1),
            "scattering": kind,
        })

    single = [s for s in shells if s["scattering"] == "single"]
    summary = {
        "absorber": absorber,
        "edge": edge,
        "n_paths_total": len(paths),
        "n_paths_in_range": len(shells),
        "n_single_scattering": len(single),
        "shells": shells[:20],
        "note": (
            "Single-scattering shells dominate the first coordination shells. "
            "Choose rmin/rmax to bracket the shell(s) of interest, then call fit_exafs. "
            "Typical first-shell M-O window: rmin=1.0, rmax=2.2 Angstrom."
        ),
    }
    return json.dumps(summary, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Reference-foil S0^2 extraction (two-step method)
# ---------------------------------------------------------------------------
# Bundled FCC / BCC metal foil CIFs so a foil fit works without the user
# uploading a foil structure. Only the cell + one atom is needed — FEFF
# rebuilds the shells by symmetry.
_FOIL_CIF_TEMPLATE = """data_{sym}
_cell_length_a {a}
_cell_length_b {a}
_cell_length_c {a}
_cell_angle_alpha 90
_cell_angle_beta 90
_cell_angle_gamma 90
_symmetry_space_group_name_H-M '{hm}'
_symmetry_Int_Tables_number {itn}
loop_
_symmetry_equiv_pos_as_xyz
{ops}
loop_
_atom_site_label
_atom_site_type_symbol
_atom_site_fract_x
_atom_site_fract_y
_atom_site_fract_z
{sym} {sym} 0.0 0.0 0.0
"""

_FCC_OPS = ("'x,y,z'\n'-x,-y,z'\n'-x,y,-z'\n'x,-y,-z'\n'z,x,y'\n'z,-x,-y'\n"
            "'-z,-x,y'\n'-z,x,-y'\n'y,z,x'\n'-y,z,-x'\n'y,-z,-x'\n'-y,-z,x'\n"
            "'y,x,-z'\n'-y,-x,-z'\n'y,-x,z'\n'-y,x,z'\n'x,z,-y'\n'-x,z,y'\n"
            "'-x,-z,-y'\n'x,-z,y'\n'z,y,-x'\n'z,-y,x'\n'-z,y,x'\n'-z,-y,-x'\n"
            "'x,y+1/2,z+1/2'\n'z,x+1/2,y+1/2'\n'y,z+1/2,x+1/2'\n"
            "'x+1/2,y,z+1/2'\n'z+1/2,x,y+1/2'\n'y+1/2,z,x+1/2'\n"
            "'x+1/2,y+1/2,z'\n'z+1/2,x+1/2,y'\n'y+1/2,z+1/2,x'")

_BCC_OPS = ("'x,y,z'\n'-x,-y,z'\n'-x,y,-z'\n'x,-y,-z'\n'z,x,y'\n'z,-x,-y'\n"
            "'-z,-x,y'\n'-z,x,-y'\n'y,z,x'\n'-y,z,-x'\n'y,-z,-x'\n'-y,-z,x'\n"
            "'y,x,-z'\n'-y,-x,-z'\n'y,-x,z'\n'-y,x,z'\n'x,z,-y'\n'-x,z,y'\n"
            "'-x,-z,-y'\n'x,-z,y'\n'z,y,-x'\n'z,-y,x'\n'-z,y,x'\n'-z,-y,-x'\n"
            "'x+1/2,y+1/2,z+1/2'\n'-x+1/2,-y+1/2,z+1/2'\n'-x+1/2,y+1/2,-z+1/2'\n"
            "'x+1/2,-y+1/2,-z+1/2'\n'z+1/2,x+1/2,y+1/2'\n'z+1/2,-x+1/2,-y+1/2'\n"
            "'-z+1/2,-x+1/2,y+1/2'\n'-z+1/2,x+1/2,-y+1/2'\n'y+1/2,z+1/2,x+1/2'\n"
            "'-y+1/2,z+1/2,-x+1/2'\n'y+1/2,-z+1/2,-x+1/2'\n'-y+1/2,-z+1/2,x+1/2'\n"
            "'y+1/2,x+1/2,-z+1/2'\n'-y+1/2,-x+1/2,-z+1/2'\n'y+1/2,-x+1/2,z+1/2'\n"
            "'-y+1/2,x+1/2,z+1/2'\n'x+1/2,z+1/2,-y+1/2'\n'-x+1/2,z+1/2,y+1/2'\n"
            "'-x+1/2,-z+1/2,-y+1/2'\n'x+1/2,-z+1/2,y+1/2'\n'z+1/2,y+1/2,-x+1/2'\n"
            "'z+1/2,-y+1/2,x+1/2'\n'-z+1/2,y+1/2,x+1/2'\n'-z+1/2,-y+1/2,-x+1/2'")

# element -> (lattice constant A, space-group H-M, Int-Tables number, ops, first-shell N)
_FOIL_METALS = {
    "Cu": (3.6149, "F m -3 m", 225, _FCC_OPS, 12),
    "Ni": (3.5240, "F m -3 m", 225, _FCC_OPS, 12),
    "Pt": (3.9242, "F m -3 m", 225, _FCC_OPS, 12),
    "Pd": (3.8907, "F m -3 m", 225, _FCC_OPS, 12),
    "Au": (4.0782, "F m -3 m", 225, _FCC_OPS, 12),
    "Ag": (4.0853, "F m -3 m", 225, _FCC_OPS, 12),
    "Al": (4.0495, "F m -3 m", 225, _FCC_OPS, 12),
    "Co": (3.5447, "F m -3 m", 225, _FCC_OPS, 12),  # fcc Co (foils commonly fcc)
    "Fe": (2.8665, "I m -3 m", 229, _BCC_OPS, 8),   # bcc alpha-Fe
    "W":  (3.1652, "I m -3 m", 229, _BCC_OPS, 8),
    "Mo": (3.1470, "I m -3 m", 229, _BCC_OPS, 8),
}


def _foil_cif_for(element: str) -> str:
    """Return a bundled metal-foil CIF for the absorber, or raise."""
    meta = _FOIL_METALS.get(element)
    if not meta:
        raise RuntimeError(
            f"No bundled foil CIF for '{element}'. Supported: "
            f"{', '.join(sorted(_FOIL_METALS))}. Provide foil_cif_path explicitly."
        )
    a, hm, itn, ops, _n = meta
    return _FOIL_CIF_TEMPLATE.format(sym=element, a=a, hm=hm, itn=itn, ops=ops)


def _fit_foil_s02(
    foil_path: str, absorber: str, edge: str, foil_cif_path: str = "",
    foil_mu_col: int = -1, rbkg: float = 1.0, kweight: int = 2,
) -> dict:
    """Step 1 of the two-step method: fit a reference foil with N fixed by the
    crystal degeneracy, floating S0^2. Returns the transferable S0^2 + metadata.

    Uses a bundled FCC/BCC metal CIF for the absorber unless foil_cif_path is
    given. First-shell metal-metal window is chosen automatically from the
    generated FEFF path R_eff.
    """
    from larch.xafs import (
        autobk, feffpath, feffit, feffit_dataset, feffit_transform,
    )
    from larch.fitting import param, guess, param_group
    from larch import Group

    # 1) foil FEFF paths (bundled metal CIF unless user provided one)
    if foil_cif_path and os.path.isfile(foil_cif_path):
        with open(foil_cif_path, "r", encoding="utf-8", errors="ignore") as fh:
            cif_text = fh.read()
        work = tempfile.mkdtemp(prefix="synchro_foil_")
        _write_feff_from_ciftext(cif_text, absorber, edge, work)
    else:
        cif_text = _foil_cif_for(absorber)
        work = tempfile.mkdtemp(prefix="synchro_foil_")
        _write_feff_from_ciftext(cif_text, absorber, edge, work)

    paths = _load_feffpaths(work)
    if not paths:
        raise RuntimeError("Foil FEFF produced no paths.")

    # 2) foil mu(E) -> chi(k)
    grp, kind = _read_xas_group(foil_path, energy_col=0, mu_col=foil_mu_col)
    if kind == "mu":
        autobk(grp.energy, grp.mu, group=grp, rbkg=rbkg, kweight=kweight)
        data = Group(k=grp.k.copy(), chi=grp.chi.copy())
    else:
        data = Group(k=np.asarray(grp.k), chi=np.asarray(grp.chi))

    # 3) first-shell metal-metal path: bracket the shortest R_eff
    first = paths[0][1]
    r0 = float(first.reff)
    rmin, rmax = max(1.5, r0 - 0.6), r0 + 0.5
    kmin, kmax = 3.0, min(14.0, float(np.nanmax(data.k)))
    sel = [(f, fp) for f, fp in paths if rmin <= float(fp.reff) <= rmax]
    if not sel:
        sel = [paths[0]]

    # 4) N fixed via path degeneracy; float s02, dr, sigma2, shared e0
    pars = param_group(
        s02=guess(0.8), del_e0=guess(1.0),
        dr=guess(0.0), ss=param(0.003, vary=True, min=0.0),
    )
    mps = [feffpath(f, s02="s02", e0="del_e0", deltar="dr", sigma2="ss")
           for f, fp in sel]
    trans = feffit_transform(kmin=kmin, kmax=kmax, kweight=kweight,
                             window="hanning", rmin=rmin, rmax=rmax)
    dset = feffit_dataset(data=data, paths=mps, transform=trans)
    result = feffit(pars, dset)

    p = result.params
    s02_v = float(p["s02"].value)
    s02_e = float(p["s02"].stderr) if p["s02"].stderr is not None else None
    # A failed/ill-conditioned reference must never silently calibrate N.
    from .exafs_validation import validate_fit
    if not bool(getattr(result, "success", False)):
        raise ValueError("Reference foil optimizer did not succeed")
    if not nonnegative_finite(s02_e):
        raise ValueError("Reference foil S0^2 standard error is unavailable or invalid")
    numeric = [s02_v, float(p["dr"].value), float(p["ss"].value),
               float(p["del_e0"].value), float(getattr(result, "rfactor", np.nan))]
    if not all(np.isfinite(v) for v in numeric):
        raise ValueError("Reference foil has non-finite fit parameters/statistics")
    foil_check = validate_fit({
        "fit_ok": True, "parameter_diagnostics": parameter_diagnostics(result),
        "amplitude_S02": s02_v, "delta_E0_eV": float(p["del_e0"].value),
        "k_window": [kmin, kmax], "r_window": [rmin, rmax],
        "fit_statistics": {"r_factor": float(result.rfactor),
                           "n_variables": int(result.nvarys)},
        "shells": [{"backscatterer": absorber,
                    "R_eff_crystal": float(fp.reff),
                    "bond_length_fit": float(fp.reff) + float(p["dr"].value),
                    "delta_R": float(p["dr"].value),
                    "sigma2": float(p["ss"].value),
                    "coordination_number": float(fp.degen),
                    "crystal_degeneracy": float(fp.degen)} for _, fp in sel],
    })
    if foil_check["verdict"] == "reject":
        raise ValueError("Reference foil failed quality checks: "
                         + "; ".join(foil_check["hard_failures"]))
    return {
        "s02": s02_v,
        "s02_err": s02_e,
        "quality_verdict": foil_check["verdict"],
        "soft_warnings": foil_check["soft_warnings"],
        "foil_element": absorber,
        "foil_shell_R": round(r0 + float(p["dr"].value), 3),
        "foil_N_fixed": round(float(first.degen), 1),
        "foil_sigma2": round(float(p["ss"].value), 5),
        "foil_r_factor": round(float(getattr(result, "rfactor", 0.0)), 5),
        "foil_r_window": [round(rmin, 2), round(rmax, 2)],
    }


def _write_feff_from_ciftext(cif_text: str, absorber: str, edge: str,
                             work: str, cluster: float = 6.0) -> None:
    """Run structure2feffinp + feff8l for an in-memory CIF string into `work`."""
    from larch.xrd.structure2feff import structure2feffinp
    from larch.xafs import feff8l

    feffinp = structure2feffinp(cif_text, absorber=absorber, edge=edge,
                                cluster_size=cluster, fmt="cif")
    inp_path = os.path.join(work, "feff.inp")
    with open(inp_path, "w", encoding="utf-8") as fh:
        fh.write(feffinp)
    feff8l(feffinp=inp_path, folder=work, verbose=False)
    if not glob.glob(os.path.join(work, "feff*.dat")):
        raise RuntimeError("feff8l produced no path files for foil CIF.")


# ---------------------------------------------------------------------------
# Tool 2 — real feffit fit over an R-window
# ---------------------------------------------------------------------------
@tool("fit_exafs", args_schema=FitExafsInput)
def fit_exafs(
    exafs_path: str, cif_path: str, absorber: str, edge: str = "K",
    rmin: float = 1.0, rmax: float = 3.0, kmin: float = 2.0, kmax: float = 12.0,
    kweight: int = 2, rbkg: float = 0.8, energy_col: int = 0, mu_col: int = -1,
    mu_mode: str = "direct", i0_col: int = 1, it_col: int = 2,
    foil_path: str = "", foil_mu_col: int = -1, foil_cif_path: str = "",
    s02_override: float = 0.0,
) -> str:
    """Run a real FEFF path-based EXAFS fit over an R-space window.

    Reads raw EXAFS data (mu(E) auto-processed via autobk, or chi(k) directly),
    includes all single-scattering FEFF paths whose R_eff falls within
    [rmin, rmax], and fits standard parameters: amplitude (S0^2 -> N),
    dR (bond length correction), sigma2 (Debye-Waller), and a shared dE0.

    Returns fitted bond length, coordination number, sigma2, R-factor,
    reduced chi^2 and 1-sigma uncertainties.
    """
    try:
        from larch.xafs import (
            autobk, feffpath, feffit, feffit_dataset, feffit_transform,
        )
        from larch.fitting import param, guess, param_group
        from larch import Group
    except ImportError as exc:
        return json.dumps({"error": f"xraylarch not available: {exc}"}, ensure_ascii=False)

    settings = current_settings()
    if (not all(np.isfinite(v) for v in (rmin, rmax, kmin, kmax, rbkg, s02_override))
            or not 0 <= rmin < rmax or not 0 <= kmin < kmax or rbkg <= 0):
        return json.dumps({"error": "Invalid finite bounds/background/S0^2 input"})
    # 1) FEFF paths
    try:
        work = _run_feff(cif_path, absorber, edge, cluster_size=max(6.0, rmax + 2.0))
    except RuntimeError as exc:
        return json.dumps({"error": str(exc)}, ensure_ascii=False)

    # 2) raw data -> chi(k)
    try:
        grp, kind = _read_xas_group(exafs_path, energy_col=energy_col, mu_col=mu_col,
                                    mu_mode=mu_mode, i0_col=i0_col, it_col=it_col)
        if kind == "mu":
            autobk(grp.energy, grp.mu, group=grp, rbkg=rbkg, kweight=kweight)
            data = Group(k=grp.k.copy(), chi=grp.chi.copy())
        else:
            data = Group(k=np.asarray(grp.k), chi=np.asarray(grp.chi))
    except Exception as exc:
        return json.dumps(
            {"error": f"Failed to process raw EXAFS data: {type(exc).__name__}: {exc}"},
            ensure_ascii=False,
        )

    # 3) select single-scattering paths in the R-window
    all_paths = _load_feffpaths(work)
    selected = [
        (f, fp) for f, fp in all_paths
        if rmin <= float(fp.reff) <= rmax and _nlegs(fp) <= 2
    ]
    requested_ms = set(settings.multiple_scattering_paths)
    ms_paths = [(f, fp) for f, fp in all_paths
                if os.path.basename(f) in requested_ms and _nlegs(fp) > 2]
    if {os.path.basename(f) for f, _ in ms_paths} != requested_ms:
        return json.dumps({"error": "An explicitly selected MS path is missing or is not multiple scattering"})
    selected.extend(ms_paths)
    assignments = group_paths([
        {"file": os.path.basename(f), "element": _backscatterer_of(fp),
         "reff": float(fp.reff), "nleg": _nlegs(fp)} for f, fp in selected], settings)
    if not selected:
        return json.dumps(
            {"error": f"No single-scattering paths in R-window [{rmin}, {rmax}] Angstrom. "
                      f"Widen the window or check list_exafs_paths output."},
            ensure_ascii=False,
        )

    # 3b) resolve the S0^2 source (two-step method):
    #   - s02_override > 0  -> fix S0^2 to that value, float N independently
    #   - foil_path given   -> fit the foil (N fixed by crystal degeneracy) to
    #                          measure a transferable S0^2, then float sample N
    #   - neither           -> DEFAULT (unchanged): float a shared amp, report
    #                          N = degeneracy * amp / 0.9 (S0^2 & N correlated)
    foil_info = None
    s02_fixed = None
    if s02_override and s02_override > 0:
        s02_fixed = float(s02_override)
    elif foil_path:
        try:
            foil_info = _fit_foil_s02(
                foil_path, absorber, edge,
                foil_cif_path=foil_cif_path, foil_mu_col=foil_mu_col,
                kweight=kweight,
            )
            s02_fixed = foil_info["s02"]
        except Exception as exc:
            return json.dumps(
                {"error": f"Reference-foil S0^2 fit failed: "
                          f"{type(exc).__name__}: {exc}"},
                ensure_ascii=False,
            )
    two_step = s02_fixed is not None
    independent_reference = (foil_info is not None
                             and not os.path.samefile(exafs_path, foil_path))
    calibration_error = foil_info["s02_err"] if independent_reference else None

    # 4) build parameter group. dR & sigma2 are shared PER backscatterer element
    #    (near-degenerate sub-shells of one element cannot be resolved
    #    independently — that over-parameterizes the fit and yields a singular
    #    matrix; grouping by element keeps the fit well-conditioned).
    #
    #    Amplitude handling depends on mode:
    #    - DEFAULT: one shared `amp` floats; N = degeneracy * amp / 0.9.
    #    - TWO-STEP: S0^2 is FIXED (from foil/override); each element gets its own
    #      floated occupancy `nfrac_j` and amp_j = S0^2 * nfrac_j, so
    #      N_j = degeneracy_j * nfrac_j is an independently fitted value with a
    #      real error bar (non-integer).
    if two_step:
        pars = param_group(del_e0=guess(1.0))
    else:
        pars = param_group(
            amp=guess(0.8),      # ~ S0^2 * (N_fit / N_crystal); starts near 0.8
            del_e0=guess(1.0),
        )
    # elem -> (dr_name, ss_name, amp_name, nfrac_name|None)
    elem_params: dict[str, tuple[str, str, str, str | None]] = {}
    model_paths = []
    shell_meta = []
    for (fname, fp), group_id in zip(selected, assignments):
        elem = _backscatterer_of(fp)
        if group_id not in elem_params:
            j = len(elem_params)
            dr_name = f"dr_{j}"
            ss_name = f"ss_{j}"
            setattr(pars, dr_name, guess(0.0))
            setattr(pars, ss_name, param(0.003, vary=True, min=0.0))
            if two_step:
                nfrac_name = f"nfrac_{j}"
                amp_name = f"amp_{j}"
                setattr(pars, nfrac_name, param(1.0, vary=True, min=0.0))
                # bake the fixed S0^2 into the amplitude expression
                setattr(pars, amp_name, param(expr=f"{s02_fixed} * {nfrac_name}"))
            else:
                nfrac_name = None
                amp_name = "amp"
            elem_params[group_id] = (dr_name, ss_name, amp_name, nfrac_name)
        dr_name, ss_name, amp_name, nfrac_name = elem_params[group_id]
        mp = feffpath(
            fname,
            s02=amp_name,
            e0="del_e0",
            deltar=dr_name,
            sigma2=ss_name,
        )
        model_paths.append(mp)
        shell_meta.append({
            "path_file": os.path.basename(fname),
            "backscatterer": elem,
            "R_eff": float(fp.reff),
            "degeneracy": float(fp.degen),
            "parameter_group": group_id,
            "scattering_type": "single" if _nlegs(fp) <= 2 else "multiple",
            "dr_param": dr_name, "ss_param": ss_name,
            "amp_param": amp_name, "nfrac_param": nfrac_name,
        })

    # 5) transform + dataset + fit
    #    Capture the INITIAL model frame (params at guess values) before the fit
    #    runs, so the frontend can animate the real starting curve converging to
    #    the real final curve. The fit itself is sub-second; the animation is a
    #    replay of true endpoints with interpolated intermediate frames.
    initial_frame = None
    try:
        trans = feffit_transform(
            kmin=kmin, kmax=kmax, kweight=kweight, window="hanning",
            rmin=rmin, rmax=rmax,
        )
        dset = feffit_dataset(data=data, paths=model_paths, transform=trans)
        try:
            initial_frame = _capture_model_frame(
                dset, pars, kmin, kmax, kweight, rmin, rmax,
            )
        except Exception:
            initial_frame = None  # non-critical
        result = feffit(pars, dset)
    except Exception as exc:
        return json.dumps(
            {"error": f"feffit fit failed: {type(exc).__name__}: {exc}"},
            ensure_ascii=False,
        )

    # 6) collect results — read from result.params (lmfit Parameters)
    fp_params = getattr(result, "params", None)

    def _pv(name):
        if fp_params is not None and name in fp_params:
            p = fp_params[name]
            return (float(p.value), float(p.stderr) if p.stderr is not None else None)
        return (None, None)

    de0_v, de0_e = _pv("del_e0")
    if two_step:
        # amp is a derived expression; its value is S0^2 * nfrac. Report the
        # fixed S0^2 that was actually used.
        amp_v, amp_e = float(s02_fixed), None
    else:
        amp_v, amp_e = _pv("amp")

    shells_out = []
    # dR/sigma2 are shared per backscatterer ELEMENT (see the param-group
    # comment above): when one element contributes more than one shell, equal
    # sigma2 across those shells is a FIT PARAMETERIZATION, never independent
    # evidence of uniform disorder. Flag it on every affected shell so
    # downstream layers cannot misread the constraint as a physics finding.
    elem_counts = Counter(m["parameter_group"] for m in shell_meta)
    for meta in shell_meta:
        dr_v, dr_e = _pv(meta["dr_param"])
        ss_v, ss_e = _pv(meta["ss_param"])
        r_fit = meta["R_eff"] + (dr_v or 0.0)
        if two_step:
            # N floated independently: N = degeneracy * nfrac, with a real
            # error bar propagated from nfrac's 1-sigma uncertainty.
            nfrac_v, nfrac_e = _pv(meta["nfrac_param"])
            cn = meta["degeneracy"] * (nfrac_v if nfrac_v is not None else 0.0)
            cn_e = (meta["degeneracy"] * nfrac_e) if nfrac_e is not None else None
        else:
            # DEFAULT (unchanged): coordination number = degeneracy * amp / 0.9
            s02_assume = 0.9
            cn = meta["degeneracy"] * ((amp_v or 0.0) / s02_assume)
            cn_e = None
        shell_entry = {
            "backscatterer": meta["backscatterer"],
            "R_eff_crystal": meta["R_eff"],
            "bond_length_fit": r_fit,
            "delta_R": dr_v,
            "delta_R_err": dr_e,
            "coordination_number": cn,
            "coordination_number_err": cn_e,
            "sigma2": ss_v,
            "sigma2_err": ss_e,
            "parameter_group": meta["parameter_group"],
            "scattering_type": meta["scattering_type"],
            "path_file": meta["path_file"],
            # reference values carried through so downstream validation can
            # compare N against the crystallographic degeneracy without
            # re-reading the CIF
            "crystal_degeneracy": meta["degeneracy"],
            "provenance": _shell_provenance(two_step),
        }
        if two_step:
            shell_entry.update(coordination_uncertainty(
                cn, cn_e, s02_fixed, calibration_error))
            shell_entry["coordination_number_parameter"] = meta["nfrac_param"]
        if elem_counts[meta["parameter_group"]] > 1:
            shell_entry["sigma2_shared"] = True
            shell_entry["sigma2_shared_note"] = (
                "sigma2 (and dR) are shared within the listed parameter_group "
                "in this fit — equal values are a fit "
                "parameterization, NOT independent evidence of uniform "
                "disorder."
            )
        if meta["scattering_type"] == "multiple":
            shell_entry.update(coordination_number=None, coordination_number_err=None,
                               effective_path_length_fit=r_fit,
                               path_scale=_pv(meta["amp_param"])[0])
            for key in ("coordination_number_err_conditional", "coordination_number_err_calibration",
                        "coordination_number_err_method", "coordination_number_parameter"):
                shell_entry.pop(key, None)
            shell_entry["provenance"]["coordination_number"] = "not_applicable"
            shell_entry["provenance"]["bond_length_fit"] = "effective_MS_length_not_pair_distance"
        shells_out.append(shell_entry)

    if two_step:
        s02_method = "manual_override" if (s02_override and s02_override > 0) \
            else "reference_foil"
        note = (
            "Real FEFF path fit (xraylarch feffit). Bond length = R_eff + dR. "
            f"S0^2 was FIXED ({s02_method}) so coordination number N was floated "
            "conditional on S0^2 with a shared occupancy per element. "
            "N errors separate conditional fitting and calibration contributions; "
            "combined errors are first-order approximations, not total systematics."
        )
    else:
        s02_method = "assumed_0.9"
        note = (
            "Real FEFF path fit (xraylarch feffit). Bond length = R_eff + dR. "
            "Coordination number assumes S0^2 = 0.9; report with caution as "
            "N and S0^2 are correlated. R-factor < 0.02 indicates a good fit. "
            "Provide a reference foil or S0^2 override to float N independently."
        )

    out = {
        "fit_ok": bool(getattr(result, "success", False)),
        "parameter_diagnostics": parameter_diagnostics(result),
        "model_config": describe_model(settings, shell_meta, result.params),
        "fit_inputs": {
            "exafs_path": os.path.abspath(exafs_path),
            "cif_path": os.path.abspath(cif_path), "absorber": absorber,
            "edge": edge, "rmin": rmin, "rmax": rmax, "kmin": kmin,
            "kmax": kmax, "kweight": kweight, "rbkg": rbkg,
            "energy_col": energy_col, "mu_col": mu_col, "mu_mode": mu_mode,
            "i0_col": i0_col, "it_col": it_col,
            "foil_path": os.path.abspath(foil_path) if foil_path else "",
            "foil_mu_col": foil_mu_col,
            "foil_cif_path": os.path.abspath(foil_cif_path) if foil_cif_path else "",
            "s02_override": s02_override,
        },
        "absorber": absorber, "edge": edge,
        "r_window": [rmin, rmax], "k_window": [kmin, kmax], "kweight": kweight,
        "amplitude_S02": amp_v,
        "amplitude_err": round(amp_e, 3) if amp_e else None,
        "s02_method": s02_method,
        "delta_E0_eV": de0_v,
        "delta_E0_err": round(de0_e, 2) if de0_e else None,
        "n_paths_fit": len(selected),
        "shells": shells_out,
        "fit_statistics": {
            "r_factor": float(getattr(result, "rfactor", float("nan"))),
            "reduced_chi_square": round(float(getattr(result, "chi2_reduced",
                                        getattr(result, "redchi", 0.0))), 3),
            "n_independent": round(float(getattr(result, "n_independent", 0.0)), 1),
            "n_variables": int(getattr(result, "nvarys", 0)),
        },
        # --- provenance block (Layer 1) ---------------------------------
        # Which numbers above were measured, which were derived from an
        # assumption, and which came from the CIF. Consumers should read this
        # instead of inferring credibility from `note` prose.
        "provenance": _top_provenance(two_step, s02_method),
        "provenance_legend": PROVENANCE_LEGEND,
        "quantity_notes": _quantity_notes(two_step, s02_method),
        "quotable_quantities": (
            ["bond_length", "coordination_number", "sigma2", "delta_E0_eV"]
            if two_step else ["bond_length", "delta_E0_eV"]
        ),
        "not_quotable_quantities": [] if two_step else ["coordination_number"],
        "coordination_number_derivation": (
            "crystal_degeneracy * nfrac (nfrac fitted, S0^2 fixed)"
            if two_step else
            "crystal_degeneracy * amp / 0.9 (amp fitted, S0^2 assumed = 0.9)"
        ),
        "note": note,
    }
    if foil_info:
        out["foil_fit"] = foil_info
    if two_step:
        s02_error = calibration_error
        out["amplitude_err"] = foil_info["s02_err"] if foil_info is not None else None
        # Shell order matches shells_out. Shared nfrac adds conditional
        # correlations too; this matrix is ONLY the common calibration term.
        ss_indices = [i for i, s in enumerate(shells_out) if s["scattering_type"] == "single"]
        out["cn_calibration_covariance_shell_indices"] = ss_indices
        out["cn_calibration_covariance"] = calibration_covariance(
            [shells_out[i]["coordination_number"] for i in ss_indices], s02_fixed, s02_error)
        out["uncertainty_notes"] = [
            "Combined N standard errors use first-order propagation with independent "
            "reference/sample measurements and N proportional to 1/S0^2. "
            "Reusing the same spectrum as foil and sample violates this assumption.",
            "cn_calibration_covariance covers only shared S0^2 calibration; "
            "shells sharing coordination_number_parameter also have correlated "
            "conditional errors. Do not combine shell errors as independent.",
            "Model choice, background/normalization and other systematics are excluded.",
        ]
        out["uncertainty_warnings"] = list((foil_info or {}).get("soft_warnings", []))
        if foil_info is not None and not independent_reference:
            out["uncertainty_warnings"].append(
                "The same spectrum was used for reference and sample; independent "
                "calibration propagation is invalid and combined N errors are unavailable.")
        if any(shells_out[i]["coordination_number_err"] is None for i in ss_indices):
            out["uncertainty_warnings"].append(
                "Combined N uncertainty is unavailable; missing calibration or "
                "conditional uncertainty must not be treated as zero.")
        if s02_error is not None and s02_error / s02_fixed > 0.1:
            out["uncertainty_warnings"].append(
                "S0^2 relative standard error exceeds 10%; check the first-order "
                "approximation with sampled refits before quoting combined errors.")

    # Allocate once so every artifact from this attempt has the same owner.
    # Standalone tool calls get their own run; engine calls share a run context.
    out.update(new_attempt(exafs_path))
    plot_dir = out["artifact_dir"]

    # 7) Generate fit plot in the immutable attempt directory.
    try:
        r_factor = float(getattr(result, "rfactor", 0.0))
        plot_path = _plot_fit(
            dset, absorber, edge, rmin, rmax, kmin, kmax, kweight,
            r_factor, plot_dir,
        )
        out["fit_plot"] = plot_path
    except Exception:
        out["fit_plot"] = None  # non-critical; fit data is still valid

    # 7b) Save fit arrays as tab-separated text for Origin import
    try:
        r_factor = float(getattr(result, "rfactor", 0.0))
        data_path = _save_fit_data(
            dset, absorber, edge, kweight, rmin, rmax, kmin, kmax,
            r_factor, plot_dir,
        )
        out["fit_data_file"] = data_path
    except Exception:
        out["fit_data_file"] = None

    # 8) Build the fit-convergence animation trajectory: the REAL initial frame
    #    (guess params) and the REAL final frame (fitted params). The frontend
    #    interpolates intermediate frames between these two true endpoints.
    #    Experimental (data) curve is shipped once as the fixed reference.
    try:
        final_frame = _frame_arrays(dset.data, kweight)  # experimental reference
        model_final = _frame_arrays(dset.model, kweight)  # fitted model
        traj = {
            "kweight": kweight,
            "k_window": [kmin, kmax], "r_window": [rmin, rmax],
            "experimental": final_frame,          # fixed blue curve
            "model_initial": initial_frame,        # green curve, frame 0 (real)
            "model_final": model_final,            # green curve, last frame (real)
            "r_factor": round(float(getattr(result, "rfactor", 0.0)), 5),
        }
        # Persist next to the plot so the server can serve it after the upload
        # dir is cleaned up; keep it out of the LLM-facing JSON to avoid bloat.
        if out.get("fit_plot"):
            traj_path = os.path.splitext(out["fit_plot"])[0] + "_traj.json"
            with open(traj_path, "w", encoding="utf-8") as fh:
                json.dump(traj, fh, ensure_ascii=False)
            out["fit_trajectory_file"] = traj_path
    except Exception:
        out["fit_trajectory_file"] = None  # non-critical

    # 9) Register the result for validate_exafs_fit so the agent can grade this
    #    fit by id instead of re-typing its numbers into a second tool call.
    #    Keep artifact ownership in the cached result as well as the science.
    try:
        from .exafs_validation import remember_fit
        out["fit_id"] = remember_fit(out.copy())
        out["next_step"] = (
            "Call validate_exafs_fit with this fit_id before reporting any of "
            "these numbers. A low R-factor alone does not establish that the "
            "fit is physically acceptable."
        )
    except Exception:
        out["fit_id"] = None  # non-critical; validation can still take fit_json

    save_json(plot_dir, "fit.json", out)

    return json.dumps(out, ensure_ascii=False, indent=2)


# ---------------------------------------------------------------------------
# Tool 3 — no-CIF fallback: XANES edge qualitative only
# ---------------------------------------------------------------------------
@tool("read_xas_edge", args_schema=ReadEdgeInput)
def read_xas_edge(exafs_path: str, absorber: str = "", energy_col: int = 0, mu_col: int = -1,
                  mu_mode: str = "direct", i0_col: int = 1, it_col: int = 2) -> str:
    """Qualitative XANES edge analysis when no CIF is available.

    Extracts edge position (E0) and white-line features from mu(E). This is
    NOT a quantitative EXAFS fit — it explicitly states that coordination
    numbers and bond lengths require a CIF + fit_exafs.
    """
    try:
        from larch.xafs import pre_edge
        grp, kind = _read_xas_group(exafs_path, energy_col=energy_col, mu_col=mu_col,
                                    mu_mode=mu_mode, i0_col=i0_col, it_col=it_col)
    except Exception as exc:
        return json.dumps(
            {"error": f"Failed to read XAS data: {type(exc).__name__}: {exc}"},
            ensure_ascii=False,
        )

    if kind != "mu":
        return json.dumps({
            "warning": "Data appears to be chi(k), not mu(E). Edge analysis needs mu(E).",
            "note": "Quantitative coordination/bond-length fitting requires a CIF (use fit_exafs).",
        }, ensure_ascii=False)

    try:
        pre_edge(grp.energy, grp.mu, group=grp)
        e0 = float(getattr(grp, "e0", np.nan))
        edge_step = float(getattr(grp, "edge_step", np.nan))
    except Exception as exc:
        return json.dumps(
            {"error": f"pre_edge failed: {type(exc).__name__}: {exc}"},
            ensure_ascii=False,
        )

    # white-line: max of normalized mu just above edge
    wl_energy = None
    wl_height = None
    try:
        norm = getattr(grp, "norm", None)
        energy = np.asarray(grp.energy)
        if norm is not None and not np.isnan(e0):
            mask = (energy > e0) & (energy < e0 + 40)
            if mask.any():
                idx = np.argmax(norm[mask])
                wl_energy = round(float(energy[mask][idx]), 2)
                wl_height = round(float(norm[mask][idx]), 3)
    except Exception:
        pass

    return json.dumps({
        "absorber": absorber or "unknown",
        "edge_energy_E0_eV": round(e0, 2) if not np.isnan(e0) else None,
        "edge_step": round(edge_step, 4) if not np.isnan(edge_step) else None,
        "white_line_energy_eV": wl_energy,
        "white_line_norm_height": wl_height,
        "analysis_type": "XANES qualitative (no CIF provided)",
        "note": (
            "This is a QUALITATIVE edge analysis only. Edge position indicates "
            "oxidation state (higher E0 = higher oxidation state). White-line "
            "intensity reflects unoccupied d/f-states. Quantitative coordination "
            "numbers and bond lengths REQUIRE a CIF structure file — upload one "
            "and use fit_exafs for a real FEFF path fit."
        ),
    }, ensure_ascii=False, indent=2)
