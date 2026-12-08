"""Explicit, validated mu(E) input. Ordinary CSV and beamline text supported."""

import re
from pathlib import Path
import numpy as np


def _tokens(line):
    return [x for x in re.split(r"[,;\s]+", line.strip().lstrip("#")) if x]


def _name(value):
    return re.sub(r"[^a-z0-9]", "", value.lower())


def read_xafs(path, verbose=True, energy_col=None, signal_col=None, unit="auto"):
    path = Path(path)
    if not path.is_file():
        raise ValueError(f"Spectrum file does not exist: {path}")
    rows, header_candidates = [], []
    malformed = 0
    for line in path.read_text(encoding="utf-8-sig", errors="replace").splitlines():
        tokens = _tokens(line)
        if len(tokens) < 2:
            continue
        try:
            row = [float(t) for t in tokens]
        except ValueError:
            if rows and not line.lstrip().startswith("#"):
                malformed += 1
            elif not rows:
                header_candidates.append(tokens)
            continue
        if not line.lstrip().startswith("#"):
            rows.append(row)
    if not rows:
        raise ValueError("No numeric spectrum data found.")
    if len({len(r) for r in rows}) != 1:
        raise ValueError("Spectrum rows have inconsistent column counts.")
    data = np.asarray(rows, float)
    headers = next(
        (h for h in reversed(header_candidates) if len(h) == data.shape[1]),
        [f"col{i}" for i in range(data.shape[1])],
    )
    names = [_name(h) for h in headers]
    messages = []

    def column(request, aliases):
        if request is not None:
            if str(request).isdigit():
                j = int(request)
                if not 0 <= j < data.shape[1]:
                    raise ValueError(f"Column index out of range: {j}")
                return j
            if _name(str(request)) not in names:
                raise ValueError(f"Column {request!r} missing; available: {headers}")
            return names.index(_name(str(request)))
        return next((i for i, name in enumerate(names) if name in aliases), None)

    ie = column(
        energy_col,
        ("e", "energy", "energyev", "energykev", "ev", "kev", "photonenergy"),
    )
    if (
        ie is None
        and data.shape[1] == 2
        and energy_col is None
        and not header_candidates
    ):
        ie = 0
        messages.append("Headerless two-column input interpreted as energy then mu(E).")
    if ie is None:
        possible = [
            i
            for i in range(data.shape[1])
            if np.isfinite(data[:, i]).all()
            and np.all(np.diff(data[:, i]) > 0)
            and data[0, i] > 1000
        ]
        if len(possible) != 1:
            raise ValueError(
                "Ambiguous energy column; specify --energy-col and --energy-unit."
            )
        ie = possible[0]
        messages.append("Energy column inferred from increasing eV values.")
    im = column(
        signal_col, ("mu", "xmu", "norm", "absorption", "xafssignal", "normalizedmu")
    )
    i0 = column(None, ("i0",))
    i1 = column(None, ("i1", "it"))
    iff = column(None, ("if", "iff", "fluorescence"))
    if im is not None:
        mu, source = data[:, im], headers[im]
    elif i0 is not None and i1 is not None:
        valid = (data[:, i0] > 0) & (data[:, i1] > 0)
        mu = np.full(len(data), np.nan)
        mu[valid] = np.log(data[valid, i0] / data[valid, i1])
        source = "ln(I0/I1)"
    elif i0 is not None and iff is not None:
        valid = data[:, i0] > 0
        mu = np.full(len(data), np.nan)
        mu[valid] = data[valid, iff] / data[valid, i0]
        source = "If/I0"
    elif data.shape[1] == 2:
        mu, source = data[:, 1 - ie], headers[1 - ie]
        messages.append("Two-column input interpreted as energy and mu(E).")
    else:
        raise ValueError(
            "Ambiguous signal columns; specify --signal-col. No variance-based guessing."
        )
    energy = data[:, ie].copy()
    if unit == "auto":
        unit = "keV" if "kev" in names[ie] else "eV"
        if unit == "eV" and np.nanmax(energy) < 100:
            raise ValueError(
                "Small energy values with no keV header; specify --energy-unit keV."
            )
    if unit.lower() == "kev":
        energy *= 1000
    elif unit.lower() != "ev":
        raise ValueError("Energy unit must be eV or keV.")
    valid = np.isfinite(energy) & np.isfinite(mu)
    removed = int((~valid).sum()) + malformed
    if removed:
        messages.append(f"Removed {removed} invalid rows.")
    if valid.sum() < 20 or removed > max(2, (len(data) + malformed) * 0.05):
        raise ValueError("Too few valid data points or more than 5% invalid rows.")
    energy, mu = energy[valid], mu[valid]
    unique, inverse = np.unique(energy, return_inverse=True)
    duplicates = len(energy) - len(unique)
    mu = np.bincount(inverse, weights=mu) / np.bincount(inverse)
    energy = unique
    if duplicates:
        messages.append(f"Averaged {duplicates} duplicate-energy observations.")
    if len(energy) < 20 or np.ptp(mu) <= 1e-12 or np.ptp(energy) < 100:
        raise ValueError(
            "Spectrum has no useful signal or insufficient energy coverage."
        )
    meta = dict(
        file=str(path.resolve()),
        n_points=len(energy),
        energy_col=headers[ie],
        intensity_source=source,
        input_unit=unit,
        output_unit="eV",
        removed_rows=removed,
        duplicates=duplicates,
        warnings=messages,
    )
    if verbose:
        print(
            f"[input] {path.name}: {len(energy)} points, {energy[0]:.1f}–{energy[-1]:.1f} eV; mu={source}",
            flush=True,
        )
    return dict(energy=energy, mu=mu, meta=meta)
