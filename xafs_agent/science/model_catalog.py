"""Finite host-owned model choices; no material names or target answers."""
import copy
import hashlib
import json

VERSION = 'xafs-model-catalog-v3-reviewed-primary-shell-variance'
MODEL_IDS = ('ss_linear_v1', 'ss_pair_variances_v1', 'ss_ms_linear_v1',
             'ss_ms_atomic_v1', 'ss_ms_bond_linear_v1', 'ss_ms_linear_complete_v1',
             'ss_primary_shell_variances_v1', 'ss_ms_primary_shell_variances_v1', 'ss_ms_primary_shell_complete_v1')

_COMMON = ['All crystallographic absorber sites with fixed CIF multiplicity weights.',
           'Shared effective amplitude and energy shift; CIF geometry remains conditional.',
           'Exact parameter count, algebraic rank and supported data budget are checked before optimization.',
           'No material-specific threshold calibration or independent structure accuracy is implied.']

_MODELS = {
    'ss_linear_v1': dict(protocol='scientific-ss', options=dict(disorder='linear', distance_model='isotropic'),
        applicability='Bounded SS reference model with one distance strain and one length-scaled path variance.',
        limitations=['One variance scaled by path length may not represent distinct bonds.'], minimum_variables=4),
    'ss_pair_variances_v1': dict(protocol='scientific-ss', options=dict(disorder='pair_variances', distance_model='isotropic'),
        applicability='SS model fitting nonnegative pair variances directly; avoids unobservable separate atomic variances.',
        limitations=['Same chemical pair shares variance across sites/shells; not an independent atomic displacement measurement.',
                      'Not a general MS disorder model; pair covariances cannot be transferred to MS without extra assumptions.'], minimum_variables=4),
    'ss_ms_linear_v1': dict(protocol='scientific-ss-ms', options=dict(disorder='linear', distance_model='isotropic'),
        applicability='SS plus generated MS paths with a parsimonious effective path-length variance constraint.',
        limitations=['Length scaling is a conditional approximation, not a correlated-phonon model.'], minimum_variables=4),
    'ss_ms_atomic_v1': dict(protocol='scientific-ss-ms', options=dict(disorder='independent_atoms', distance_model='isotropic'),
        applicability='SS/MS geometric derivatives of independent isotropic species displacements; use only if rank/budget allow.',
        limitations=['No interatom displacement correlations; algebraic rank does not guarantee data sensitivity.'], minimum_variables=4),
    'ss_ms_bond_linear_v1': dict(protocol='scientific-ss-ms', options=dict(disorder='linear', distance_model='bond_types'),
        applicability='SS/MS half-perimeter changes grouped by chemical bond class when one isotropic strain is inadequate.',
        limitations=['Bond-class strains do not reconstruct a unique atomic structure; extra variables must be identifiable.'], minimum_variables=4),
    'ss_ms_linear_complete_v1': dict(protocol='scientific-ss-ms', options=dict(disorder='linear', distance_model='isotropic', threshold=1e-9),
        applicability='Finite-inventory convergence counterpart of ss_ms_linear_v1; retain near-complete generated path inventory.',
        limitations=['Still bounded by candidate radius, MS leg count and internal FEFF pruning; not all possible scattering paths.'], minimum_variables=4),
    'ss_primary_shell_variances_v1': dict(protocol='scientific-ss', options=dict(disorder='primary_shell_variances',distance_model='isotropic'),
        applicability='All-site primary SS geometrical shells have separate effective variances; outer SS share a length-scaled variance.',
        limitations=['Geometry groups use fixed0.01A maximum span inside each site nearest+0.3A; not a claim of experimental shell resolution.',
                     'Outer disorder remains empirical; all omitted generated SS paths require a fitted transfer law.'],minimum_variables=4),
    'ss_ms_primary_shell_variances_v1': dict(protocol='scientific-ss-ms', options=dict(disorder='primary_shell_variances',distance_model='isotropic'),
        applicability='Primary SS shell variances with retained SS/MS paths; outer SS and MS keep one explicit empirical length-scaled variance.',
        limitations=['Primary SS variances do not determine an atomic displacement covariance or MS disorder.',
                     'MS outer variance is a declared approximation, requiring postfit tail and uncertainty review.'],minimum_variables=4),
    'ss_ms_primary_shell_complete_v1': dict(protocol='scientific-ss-ms', options=dict(disorder='primary_shell_variances',distance_model='isotropic',threshold=1e-9),
        applicability='Finite-inventory convergence counterpart of primary SS-shell variances with retained SS/MS; near-complete generated paths.',
        limitations=['Candidate radius, leg limit and internal FEFF pruning still bound the inventory.',
                     'MS/outer variance remains the declared empirical length law; not an atomic covariance model.'],minimum_variables=4),
}


def catalog():
    entries = []
    for model_id in MODEL_IDS:
        entries.append(dict(model_id=model_id, **copy.deepcopy(_MODELS[model_id]),
            assumptions=list(_COMMON), sites='all', review_status='conditional_model_definition',
            scientific_validation='Requires recorded controls; not certified for every material',
            path_policy='Host radius/leg limits and complex-window contribution screening; postfit tail check required'))
    result = dict(schema_version=VERSION, models=entries, selection_features='CIF geometry, measured signal, budget and bound diagnostics only',
                  calibration_owner='host', physical_gate_owner='host', minimum_variables_note='Lower bound; exact count depends on selected paths')
    result['sha256'] = hashlib.sha256(json.dumps(result, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    return result


def resolve(model_id, supplied=None, protocol='scientific-ss'):
    """Only catalog-owned fields change; preserve host calibration/read/gate settings."""
    cfg = dict(supplied or {})
    allowed = cfg.get('allowed_model_ids')
    if allowed is not None and (not isinstance(allowed, (list, tuple)) or
            any(m not in MODEL_IDS for m in allowed) or len(set(allowed)) != len(allowed)):
        raise ValueError('Invalid host allowed_model_ids')
    if model_id is None:
        return cfg, protocol, dict(status='host_fixed', model_id=None, catalog_version=VERSION)
    if model_id not in MODEL_IDS or (allowed is not None and model_id not in allowed):
        raise ValueError('Unknown or host-disabled scientific model_id')
    entry = _MODELS[model_id]
    cfg.update(entry['options'], sites='all', identifiability_policy='reject')
    selection = dict(status='explicit_catalog_choice', model_id=model_id, catalog_version=VERSION,
                     catalog_sha256=catalog()['sha256'], requested_host_protocol=protocol,
                     effective_protocol=entry['protocol'], overridden_model_fields=sorted(entry['options']),
                     assumptions=list(_COMMON), limitations=list(entry['limitations']))
    return cfg, entry['protocol'], selection
