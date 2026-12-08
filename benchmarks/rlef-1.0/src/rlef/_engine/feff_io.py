# -*- coding: utf-8 -*-
"""
CIF -> feff.inp -> feff6l -> scattering paths.

Ported from the monolith.  pymatgen's ``MPEXAFSSet`` writes a FEFF8-flavoured
``feff.inp``; feff6l only understands a small keyword subset, so we trim it and
inject a ``HOLE`` card.  ``run_feff`` executes feff6l and parses ``files.dat``
into ``ScatPath`` records using larch's ``feffpath`` for the authoritative
reff / degen / nleg.
"""

from __future__ import annotations

import shutil
import subprocess
import sys
import os
from dataclasses import dataclass
from pathlib import Path
from typing import List, Optional

from larch.xafs import feffpath
from pymatgen.core import Structure
from pymatgen.io.feff.sets import MPEXAFSSet

from rlef._engine.constants import EDGE_TO_HOLE, FEFF6L_ALLOWED


@dataclass
class ScatPath:
    """One FEFF scattering path (a candidate for the fit)."""

    index: int
    filename: str
    filepath: str
    reff: float
    degen: float
    nleg: int
    amp_ratio: float
    type: str  # "SS" (single scattering) or "MS"
    geom: str = ""
    source: str = ""  # which CIF this path came from (multi-structure fits)


def cif_to_feff_inp(
    cif_path: str, work_dir: Path, absorber_index: int, edge: str, cluster_radius: float
) -> Path:
    """Generate a feff6l-compatible ``feff.inp`` from a CIF."""
    work_dir.mkdir(parents=True, exist_ok=True)

    struct = Structure.from_file(cif_path)
    struct.remove_oxidation_states()

    feff_set = MPEXAFSSet(
        absorbing_atom=absorber_index,
        structure=struct,
        edge=edge,
        radius=cluster_radius,
    )
    feff_set.write_input(str(work_dir))

    inp = work_dir / "feff.inp"
    ihole = EDGE_TO_HOLE.get(edge.upper(), 4)

    with open(inp, "r", encoding="utf-8") as f:
        lines = f.readlines()

    out: List[str] = []
    in_pot = in_atm = False
    hole_done = False
    for line in lines:
        s = line.strip()
        if not s or s.startswith("*"):
            out.append(line)
            continue
        tok = s.upper().split()
        kw = tok[0]

        if kw == "POTENTIALS":
            in_pot, in_atm = True, False
        elif kw == "ATOMS":
            in_pot, in_atm = False, True
        elif kw == "END":
            in_pot = in_atm = False

        if in_pot or in_atm:
            if kw == "CONTROL" and not hole_done:
                out.append(f"HOLE  {ihole}  1.0\n")
                hole_done = True
            out.append(line)
            continue

        if kw not in FEFF6L_ALLOWED:
            continue
        if kw == "CONTROL" and not hole_done:
            out.append(f"HOLE  {ihole}  1.0\n")
            hole_done = True
        out.append(line)

    if not hole_done:
        out.insert(0, f"HOLE  {ihole}  1.0\n")

    with open(inp, "w", encoding="utf-8") as f:
        f.writelines(out)
    return inp


def find_feff6l() -> str:
    """Locate the feff6l executable.

    Search order: RLEF_FEFF6L, package directory, Larch binary, then PATH.
    """
    override = os.environ.get("RLEF_FEFF6L")
    if override:
        executable = Path(override).expanduser().resolve()
        if not executable.is_file() or (sys.platform != "win32" and not os.access(executable, os.X_OK)):
            raise RuntimeError("RLEF_FEFF6L must point to an existing executable file.")
        return str(executable)
    here = Path(__file__).resolve().parent
    windows = sys.platform == "win32"
    names = ("feff6l.exe", "feff6l") if windows else ("feff6l",)
    platform_folder = "win64" if windows else "darwin64" if sys.platform == "darwin" else "linux64"
    for name in names:
        cand = here / name
        if cand.is_file() and (windows or os.access(cand, os.X_OK)):
            return str(cand)
    try:
        import larch

        base = Path(larch.__file__).parent / "bin"
        # Larch ships all three platforms together. Never choose a Windows or
        # macOS executable merely because it appears first in a glob on Linux.
        cands = [base / platform_folder / name for name in names]
        for c in cands:
            if c.is_file() and (windows or os.access(c, os.X_OK)):
                return str(c)
    except Exception:
        pass
    for name in names:
        found = shutil.which(name)
        if found:
            return found
    raise RuntimeError(
        "Platform-compatible feff6l executable not found. Either place feff6l next to this "
        "package, install xraylarch (it ships feff6l), or add feff6l to PATH."
    )


def run_feff(
    work_dir: Path, timeout: int = 600, log_fn=print, source: str = ""
) -> List[ScatPath]:
    """Run feff6l in ``work_dir`` and parse ``files.dat`` into ScatPath list."""
    feff_exe = find_feff6l()
    log_fn(f"Running feff6l ({feff_exe}) in {work_dir} ...")
    res = subprocess.run(
        [feff_exe], cwd=str(work_dir), capture_output=True, text=True, timeout=timeout
    )
    if res.returncode != 0:
        log_fn(res.stdout)
        log_fn(res.stderr)
        for log_name in ("feff.err", "feffrun_feff.log"):
            p = work_dir / log_name
            if p.exists():
                log_fn(f"\n[{log_name}]\n" + p.read_text(errors="ignore"))
        raise RuntimeError("feff6l calculation failed")

    return read_feff_paths(work_dir, source=source, log_fn=log_fn)


def read_feff_paths(work_dir: Path, source: str = "", log_fn=print) -> List[ScatPath]:
    """Read an existing calculation without rerunning FEFF."""
    files_dat = work_dir / "files.dat"
    if not files_dat.exists():
        raise RuntimeError("feff6l produced no files.dat")

    paths: List[ScatPath] = []
    for line in files_dat.read_text(errors="ignore").splitlines():
        s = line.strip()
        if not s.startswith("feff"):
            continue
        parts = s.split()
        fname = parts[0]
        fpath = str(work_dir / fname)
        try:
            amp_ratio = float(parts[2]) if len(parts) > 2 else 0.0
        except ValueError:
            amp_ratio = 0.0
        try:
            po = feffpath(fpath)
            sp = ScatPath(
                index=len(paths),
                filename=fname,
                filepath=fpath,
                reff=float(po.reff),
                degen=float(po.degen),
                nleg=int(po.nleg),
                amp_ratio=amp_ratio,
                type="SS" if int(po.nleg) == 2 else "MS",
                geom=getattr(po, "geom", "") or "",
                source=source,
            )
            paths.append(sp)
        except Exception as e:
            log_fn(f"Skipping {fname}: {e}")
    log_fn(f"Parsed {len(paths)} scattering paths")
    return paths
