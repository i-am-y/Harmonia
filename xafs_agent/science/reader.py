"""Strict spectrum input: column selection never falls back after an error."""
from contextlib import contextmanager
from contextvars import ContextVar
from pathlib import Path
import re
import numpy as np

_READ_OPTIONS = ContextVar('xafs_read_options', default=('auto', 'auto', 'strict'))

@contextmanager
def read_options(data_kind='auto', energy_unit='auto', axis_policy='strict'):
    if data_kind not in {'auto', 'mu', 'chi'} or energy_unit not in {'auto', 'eV', 'keV'}:
        raise ValueError('Invalid data_kind or energy_unit')
    if axis_policy not in {'strict', 'sort_merge'}:
        raise ValueError('axis_policy must be strict or sort_merge')
    token = _READ_OPTIONS.set((data_kind, energy_unit, axis_policy))
    try:
        yield
    finally:
        _READ_OPTIONS.reset(token)

def read_xas_group(exafs_path, energy_col=0, mu_col=-1, mu_mode='direct', i0_col=1, it_col=2,
                   data_kind=None, energy_unit=None, axis_policy=None):
    from larch import Group
    default_kind, default_unit, default_axis = _READ_OPTIONS.get()
    axis_policy = axis_policy or default_axis
    if axis_policy not in {'strict', 'sort_merge'}:
        raise ValueError('axis_policy must be strict or sort_merge')
    data_kind, energy_unit = data_kind or default_kind, energy_unit or default_unit
    if data_kind not in {'auto', 'mu', 'chi'} or energy_unit not in {'auto', 'eV', 'keV'}:
        raise ValueError('Invalid spectrum kind or energy unit')
    if mu_mode not in {'direct', 'trans', 'fluo'}:
        raise ValueError('mu_mode must be direct, trans or fluo')
    rows, headers, started = [], [], False
    for number, line in enumerate(Path(exafs_path).read_text(encoding='utf-8-sig', errors='strict').splitlines(), 1):
        text = line.strip()
        if not text:
            continue
        if text.startswith('#'):
            headers.append(text.lstrip('#').strip())
            continue
        fields = text.split()
        try:
            row = [float(v) for v in fields]
        except ValueError:
            if started:
                raise ValueError(f'Non-numeric spectrum row at line {number}')
            headers.append(text)
            continue
        started = True
        if rows and len(row) != len(rows[0]):
            raise ValueError(f'Inconsistent column count at line {number}')
        rows.append(row)
    data = np.asarray(rows, dtype=float)
    if data.ndim != 2 or len(rows) < 3 or data.shape[1] < 2:
        raise ValueError('Spectrum needs at least three numeric rows and two columns')
    ncol = data.shape[1]
    def column(value, name):
        if isinstance(value, bool) or not isinstance(value, int) or not 0 <= value < ncol:
            raise ValueError(f'{name}={value} is outside the {ncol} spectrum columns')
        return value
    ec = column(energy_col, 'energy_col')
    labels = {}
    for header in headers:
        match = re.match(r'Column\.(\d+)\s*:\s*(.*)', header, re.I)
        if match:
            labels[int(match[1])-1] = match[2].lower()
        parts = header.lower().split()
        if len(parts) == ncol and any(p in {'energy', 'e', 'k', 'mu', 'chi', 'energy(kev)', 'energy(ev)'} for p in parts):
            labels.update(enumerate(parts))
    mc = mu_col
    if mu_mode == 'direct':
        if mc == -1:
            mc = next((i for i, label in labels.items() if any(t in label for t in
                       ('ratio(it)', 'ln(i0/it)', 'ln(i0/i1)', 'ln(io/it)'))), None)
            if mc is None:
                mc = next((i for i, label in labels.items() if label.strip() in {'mu', 'chi'}), None)
            if mc is None:
                mc = next((i for i, label in labels.items() if any(t in label for t in ('ratio(if)', 'if/i0', 'if/io'))), None)
            if mc is None:
                if ncol != 2:
                    raise ValueError('Ambiguous multi-column spectrum: specify mu_col explicitly')
                mc = 1
        mc = column(mc, 'mu_col')
        signal = data[:, mc]
    else:
        ic, tc = column(i0_col, 'i0_col'), column(it_col, 'it_col')
        i0, transmitted = data[:, ic], data[:, tc]
        if np.any(i0 <= 0) or (mu_mode == 'trans' and np.any(transmitted <= 0)):
            raise ValueError('Raw intensities must be positive for the requested normalization')
        signal = np.log(i0 / transmitted) if mu_mode == 'trans' else transmitted / i0
    axis = data[:, ec]
    if not np.isfinite(axis).all() or not np.isfinite(signal).all():
        raise ValueError('Selected spectrum columns contain non-finite values')
    original_points = len(axis)
    reordered = bool(np.any(np.diff(axis) < 0))
    duplicate_points = original_points - len(np.unique(axis))
    if np.any(np.diff(axis) <= 0):
        if axis_policy == 'strict':
            raise ValueError('Spectrum axis must be strictly increasing; explicitly choose sort_merge to sort and mean exact duplicate signal values')
        order = np.argsort(axis, kind='stable')
        axis, signal = axis[order], signal[order]
        unique, index, count = np.unique(axis, return_index=True, return_counts=True)
        signal = np.add.reduceat(signal, index) / count
        axis = unique
        if len(axis) < 3:
            raise ValueError('Fewer than three unique axis values')
    kind = data_kind
    axis_label = labels.get(ec, '')
    if kind == 'auto':
        if mu_mode != 'direct' or energy_unit != 'auto' or 'energy' in axis_label:
            kind = 'mu'
        elif axis_label == 'k' or labels.get(mc, '') == 'chi':
            kind = 'chi'
        else:
            kind = 'mu' if axis.max() > 40 else 'chi'
    if kind == 'chi' and (mu_mode != 'direct' or energy_unit != 'auto'):
        raise ValueError('chi(k) requires direct data and no energy-unit conversion')
    unit = energy_unit
    if kind == 'mu':
        if unit == 'auto':
            unit = 'keV' if 'kev' in axis_label or axis.max() < 100 else 'eV'
        group = Group(energy=axis * (1000 if unit == 'keV' else 1), mu=signal)
    else:
        if axis.min() < 0:
            raise ValueError('k must be nonnegative')
        group = Group(k=axis, chi=signal)
    group.read_provenance = dict(data_kind=kind, requested_kind=data_kind, energy_col=ec,
        mu_col=mc if mu_mode == 'direct' else None, mu_mode=mu_mode,
        i0_col=i0_col if mu_mode != 'direct' else None, it_col=it_col if mu_mode != 'direct' else None,
        energy_unit=unit if kind == 'mu' else None, points=len(axis), filtered_points=0,
        axis_policy=axis_policy, original_points=original_points, reordered=reordered,
        exact_duplicate_points_merged=duplicate_points if axis_policy == 'sort_merge' else 0,
        duplicate_aggregation='arithmetic_mean_signal' if duplicate_points and axis_policy == 'sort_merge' else None)
    return group, kind
