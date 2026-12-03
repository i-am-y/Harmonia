"""Pre-optimization expression checks; not statistical Fisher-information claims."""
import numpy as np


def pair_name(row):
    if row['nleg'] != 2:
        raise ValueError('pair_variances is defined only for single-scattering paths')
    species = sorted({str(g[0]) for g in row['geometry']})
    if not 1 <= len(species) <= 2:
        raise ValueError('SS pair geometry must contain one or two chemical species')
    return 'ss_' + '_'.join(species)


def coefficients(rows, cfg, reference):
    from .scientific_fit import bond_length_coefficients
    if cfg['distance_model'] == 'isotropic':
        distance = [dict(dr=r['reff'] / reference) for r in rows]
    elif cfg['distance_model'] == 'bond_types':
        distance = [bond_length_coefficients(r['geometry'], reference) for r in rows]
    else:
        raise ValueError('Unknown distance model')
    mode = cfg['disorder']
    if mode == 'linear':
        disorder = [dict(ss=r['reff'] / reference) for r in rows]
    elif mode == 'pair_variances':
        disorder = [{pair_name(r): 1.0} for r in rows]
    elif mode == 'primary_shell_variances':
        from .primary_shells import disorder_coefficients
        disorder = disorder_coefficients(rows, reference)
    elif mode in ('independent_atoms', 'axial'):
        key = 'displacement_coefficients' if mode == 'independent_atoms' else 'axial_coefficients'
        disorder = [r[key] for r in rows]
    elif mode == 'debye':
        disorder = None
    else:
        raise ValueError('Unknown disorder model')
    return distance, disorder


def linear_design(block):
    if block is None:
        return dict(status='nonlinear_not_assessable', parameters=['theta'], rank=None, nullity=None)
    names = sorted({n for row in block for n in row})
    matrix = np.asarray([[row.get(n, 0.) for n in names] for row in block], dtype=float)
    if not names or not len(block) or not np.all(np.isfinite(matrix)):
        raise ValueError('Missing or nonfinite path parameter design')
    singular = np.linalg.svd(matrix, compute_uv=False)
    rank = int(np.linalg.matrix_rank(matrix))
    return dict(status='rank_deficient' if rank < len(names) else 'full_algebraic_rank', parameters=names,
                rank=rank, columns=len(names), nullity=len(names)-rank, singular_values=singular.tolist(),
                matrix=matrix.tolist())


def preflight(rows, cfg, reference):
    from .scientific_protocol import ScientificInputError, VERSION
    distance, disorder = coefficients(rows, cfg, reference)
    review = dict(schema_version='xafs-model-design-v1', distance=linear_design(distance),
                  disorder=linear_design(disorder), path_labels=[r['label'] for r in rows],
                  scope='Path-expression algebra only; full rank is not noise-aware statistical identifiability',
                  policy=cfg.get('identifiability_policy', 'reject'))
    deficient = [k for k in ('distance', 'disorder') if review[k]['status'] == 'rank_deficient']
    if deficient and review['policy'] == 'reject':
        raise ScientificInputError(dict(fit_ok=False, error='Algebraically nonidentifiable selected model: ' + ', '.join(deficient),
            error_code='model_algebraically_nonidentifiable', scientific_interface_version=VERSION,
            error_stage='model_preflight', retryable=True, model_design=review,
            retry_hints=['Choose an allowed identifiable constrained model; extra optimizer steps or wider windows cannot remove an exact expression null space.',
                         'SS atomic-displacement sums may be represented as observable pair variances; MS requires its own justified disorder model.']))
    return distance, disorder, review
