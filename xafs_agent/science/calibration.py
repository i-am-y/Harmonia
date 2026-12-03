"""Host-owned identity routing; standard execution is a separate bounded stage."""
import copy
import hashlib
import json
import math
from pathlib import Path

REGISTRY = Path(__file__).with_name('calibration_registry.json')
POLICIES = {'auto_conditional', 'reviewed_only', 'off'}


def registry_path(configured=None):
    """A configured relative registry is project-relative, independent of caller cwd."""
    if configured is None:
        return REGISTRY
    path=Path(configured).expanduser()
    return path if path.is_absolute() else Path(__file__).resolve().parents[2]/path


def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def _sha(value):
    return isinstance(value, str) and len(value) == 64 and all(c in '0123456789abcdef' for c in value)


def validate_candidate(record, *, absorber=None, edge=None, protocol=None, config=None,
                       sample_sha=None, cif_sha=None):
    """A numerical candidate is usable conditionally, never a reviewed standard."""
    if not isinstance(record, dict):
        raise ValueError('Conditional calibration must be a provenance record')
    for key in ('id', 'source', 'protocol'):
        if not isinstance(record.get(key), str) or not record[key].strip():
            raise ValueError('Missing conditional calibration ' + key)
    if record.get('review_status') != 'provisional' or record.get('state') != 'conditional_candidate':
        raise ValueError('Only an explicitly provisional, non-rejected candidate is allowed')
    if record.get('source_gate') not in {'good', 'acceptable', 'caveat'}:
        raise ValueError('Rejected or unvalidated standard cannot supply S02')
    for key in ('reference_exafs_sha256', 'reference_cif_sha256', 'source_fit_sha256'):
        if not _sha(record.get(key)):
            raise ValueError('Missing conditional calibration provenance: ' + key)
    for key in ('value', 'standard_error'):
        v = record.get(key)
        if key == 'standard_error' and v is None:
            continue
        if isinstance(v, bool) or not isinstance(v, (int, float)) or not math.isfinite(v) or v < 0 or (key == 'value' and v == 0):
            raise ValueError('Invalid conditional calibration ' + key)
    if record.get('standard_cn_confirmed') is not False or record.get('transferability_confirmed') is not False:
        raise ValueError('Conditional candidate must retain unconfirmed scientific review flags')
    if not isinstance(record.get('compatible_model'), dict) or not record['compatible_model']:
        raise ValueError('Calibration model compatibility is required')
    scope = record.get('sample_scope')
    if not isinstance(scope, list) or not scope or any(
            not isinstance(s, dict) or not _sha(s.get('exafs_sha256')) or not _sha(s.get('cif_sha256')) for s in scope):
        raise ValueError('Conditional calibration requires explicit spectrum/CIF scope')
    for value, key in [(absorber, 'absorber'), (edge, 'edge'), (protocol, 'protocol')]:
        if value is not None and record.get(key) != value:
            raise ValueError('Conditional calibration ' + key + ' mismatch')
    if config is not None and any(config.get(k) != v for k, v in record['compatible_model'].items()):
        raise ValueError('Calibration and sample path/parameter models are incompatible')
    if sample_sha is not None:
        if sample_sha == record['reference_exafs_sha256']:
            raise ValueError('Self-calibration cannot validate a foil')
        if not any(s['exafs_sha256'] == sample_sha and s['cif_sha256'] == cif_sha for s in scope):
            raise ValueError('Sample spectrum/CIF outside conditional calibration scope')
    return record


def resolve(arguments, config, protocol):
    """Resolve by identity, never by filename or proximity to target CN."""
    cfg = copy.deepcopy(config)
    policy = cfg['calibration_policy']
    if policy not in POLICIES:
        raise ValueError('Unknown calibration_policy')
    reviewed = cfg.get('calibration_record')
    candidate = cfg.get('conditional_calibration_record')
    if reviewed is not None and candidate is not None:
        raise ValueError('Conflicting reviewed and conditional calibration records')
    if candidate is not None:
        if policy != 'auto_conditional':
            raise ValueError('Conditional record requires auto_conditional policy')
        validate_candidate(candidate, absorber=arguments.get('absorber'), edge=arguments.get('edge', 'K'),
            protocol=protocol, config=cfg, sample_sha=digest(arguments['exafs_path']), cif_sha=digest(arguments['cif_path']))
        return cfg, dict(status='conditional_applied', record_id=candidate['id'], source='explicit_host_record')
    if reviewed is not None:
        return cfg, dict(status='reviewed_applied', record_id=reviewed['id'], source='explicit_host_record')
    if policy == 'off':
        return cfg, dict(status='disabled', reason='Host disabled automatic registry matching')
    if cfg.get('fit_s02') is not None:
        return cfg, dict(status='explicit_numeric_only', reason='Host fixed denominator has no reviewed provenance; auto matching skipped')
    if cfg.get('audit_role')=='calibration_standard':
        return cfg, dict(status='standard_excluded',reason='Standard audit role never calibrates itself')
    if cfg.get('calibration_standard') is not None:
        if policy!='auto_conditional':
            raise ValueError('Host foil recipe requires auto_conditional policy')
        from .standard_calibration import validate_recipe
        recipe=validate_recipe(cfg['calibration_standard'],explicit=True)
        return cfg,dict(status='host_standard_required',recipe_id=recipe['id'],
            standard_recipe=copy.deepcopy(recipe),source='explicit_host_recipe')
    path = registry_path(cfg.get('calibration_registry_path'))
    raw = path.read_bytes()  # missing/corrupt registry is an explicit error, not silent fallback
    registry = json.loads(raw)
    if registry.get('schema_version') != 'xafs-calibration-registry-v1':
        raise ValueError('Unsupported calibration registry schema')
    decision = dict(registry_sha256=hashlib.sha256(raw).hexdigest(), registry_id=registry['id'])
    specimen = digest(arguments['exafs_path']); structure = digest(arguments['cif_path'])
    if specimen in registry['standard_spectrum_sha256']:
        return cfg, dict(decision, status='standard_excluded', reason='Calibration-input foil excluded from self-calibration')
    if policy=='auto_conditional':
        from .standard_calibration import validate_recipe
        recipes=[r for r in registry.get('standard_recipes',[]) if
            r.get('absorber')==arguments.get('absorber') and r.get('edge')==arguments.get('edge','K') and
            any(s['exafs_sha256']==specimen and s['cif_sha256']==structure for s in r.get('sample_scope',[]))]
        if len(recipes)>1:
            raise ValueError('Ambiguous calibration registry: multiple paired standard recipes')
        if recipes:
            recipe=validate_recipe(recipes[0])
            return cfg,dict(decision,status='host_standard_required',recipe_id=recipe['id'],
                standard_recipe=copy.deepcopy(recipe),source='identity_bound_host_recipe')
    matches = []; mismatches=[]
    for record in registry['records']:
        if record['absorber'] != arguments.get('absorber') or record['edge'] != arguments.get('edge', 'K') or record['protocol'] != protocol:
            continue
        if not any(s['exafs_sha256'] == specimen and s['cif_sha256'] == structure for s in record['sample_scope']):
            continue
        differences={k:dict(standard=v,sample=cfg.get(k)) for k,v in record['compatible_model'].items() if cfg.get(k)!=v}
        if differences:
            mismatches.append(dict(record_id=record['id'],model_differences=differences))
            continue
        if record.get('review_status') == 'reviewed':
            from .quantities import validate_calibration
            validate_calibration(record, arguments.get('absorber'), arguments.get('edge', 'K'))
        elif policy == 'auto_conditional':
            validate_candidate(record, absorber=arguments.get('absorber'), edge=arguments.get('edge', 'K'),
                protocol=protocol, config=cfg, sample_sha=specimen, cif_sha=structure)
        else:
            continue
        matches.append(record)
    if len(matches) > 1:
        raise ValueError('Ambiguous calibration registry: multiple compatible records')
    if not matches:
        return cfg, dict(decision, status='no_compatible_record', reason='No eligible standard for this spectrum/CIF, edge, model and policy',
            candidate_mismatches=mismatches,assumed_denominator=None,
            action='Fit amplitude and distance only; no implicit S02 or coordination number.')
    record = matches[0]
    key = 'calibration_record' if record['review_status'] == 'reviewed' else 'conditional_calibration_record'
    cfg[key] = copy.deepcopy(record); cfg['fit_s02'] = record['value']
    return cfg, dict(decision, status='reviewed_applied' if key == 'calibration_record' else 'conditional_applied', record_id=record['id'])
