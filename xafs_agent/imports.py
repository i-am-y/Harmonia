"""Explicit external fit import; a downloaded JSON is revalidated, never trusted by ID."""
import hashlib
import json
from pathlib import Path
from .science.service import normalize_result
from .science.gate import validate_scientific
from .science.integrity import nonfinite_paths

def file_sha256(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def load_external_fit(path, exafs_path, cif_path, absorber, edge):
    path = Path(path).expanduser().resolve()
    raw = json.loads(path.read_text(encoding='utf-8-sig'))
    if not isinstance(raw, dict) or raw.get('schema_version') != 'xafs-fit-v4':
        raise ValueError('Import requires a full xafs-fit-v4 fit JSON, not a score/summary or retyped report')
    if nonfinite_paths(raw):
        raise ValueError('External result contains non-finite numbers')
    provenance = raw.get('input_provenance') or {}
    for name, actual in [('exafs_sha256', exafs_path), ('cif_sha256', cif_path)]:
        if not actual or provenance.get(name) != file_sha256(actual):
            raise ValueError(f'External fit {name} differs from supplied local input')
    if raw.get('absorber') != absorber or raw.get('edge') != edge:
        raise ValueError('External absorber/edge differs from request')
    required = ('scientific_model', 'structure', 'parameter_budget', 'parameter_errors',
                'window_provenance', 'curves')
    if any(not isinstance(raw.get(key), dict) or not raw[key] for key in required):
        raise ValueError('External fit lacks full scientific configuration/evidence')
    if not provenance.get('fitter_sha256') or not provenance.get('backend_sha256'):
        raise ValueError('External fitter/backend identity is missing')
    import re
    if any(not re.fullmatch('[0-9a-f]{64}', provenance[key]) for key in ('fitter_sha256','backend_sha256')):
        raise ValueError('External fitter/backend hashes must be SHA256 strings')
    import numpy as np
    for axis, signal in [('data_k','data_chi'),('model_k','model_chi')]:
        x,y=np.asarray(raw['curves'].get(axis)),np.asarray(raw['curves'].get(signal))
        if x.ndim!=1 or y.ndim!=1 or len(x)<3 or x.shape!=y.shape or np.any(np.diff(x)<=0):
            raise ValueError('Invalid external fit curves')
    fit = normalize_result(raw)
    fit['source_fit_id'] = fit.get('fit_id')
    fit['fit_id'] = 'import_' + file_sha256(path)[:20]
    # Remote/model-supplied artifact paths must not select arbitrary local files.
    for key in ('fit_plot', 'fit_data_file', 'fit_trajectory_file', 'artifact_dir', 'validation', 'validation_file'):
        fit.pop(key, None)
    fit['full_fit_file'] = str(path)
    fit['full_fit_sha256'] = file_sha256(path)
    fit['import_provenance'] = dict(source_file_sha256=file_sha256(path),
        verification='local input bytes match; local gate rerun; numerical optimization not replayed')
    fit['validation'] = dict(validate_scientific(fit), fit_id=fit['fit_id'], validation_source='verified_import')
    return fit
