"""CIF/FEFF geometry groups for primary SS variances, with explicit outer law.

These are effective path variances. They are not independently determined
atomic displacements and are never transferred to MS as a covariance model.
"""
import hashlib
import json
import math

VERSION = 'primary-SS-shell-variance-v1'
GEOMETRY_SPAN_A = .01
PRIMARY_SPAN_A = .3

def groups(inventory):
    ss = [r for r in inventory if r['nleg'] == 2]
    if not ss:
        raise ValueError('Primary shell model requires generated SS paths')
    if len({r['label'] for r in inventory}) != len(inventory):
        raise ValueError('Generated path labels must be unique')
    nearest = {}
    for row in ss:
        if not math.isfinite(row['reff']) or row['reff'] <= 0:
            raise ValueError('Primary SS geometry requires a positive finite Reff')
        nearest[row['site_index']] = min(nearest.get(row['site_index'], math.inf), row['reff'])
    primary = [r for r in ss if r['reff'] <= nearest[r['site_index']] + PRIMARY_SPAN_A]
    descriptions = []
    mapping = {}
    for site in sorted(nearest):
        site_paths = [r for r in primary if r['site_index'] == site]
        for ligand in sorted({r['backscatterer'] for r in site_paths}):
            ordered = sorted((r for r in site_paths if r['backscatterer'] == ligand), key=lambda r:(r['reff'],r['label']))
            clusters = []
            for row in ordered:
                if not clusters or row['reff'] - clusters[-1][0]['reff'] > GEOMETRY_SPAN_A:
                    clusters.append([row])
                else:
                    clusters[-1].append(row)
            for index, cluster in enumerate(clusters):
                name = f'ss_primary_s{site}_{ligand}_g{index}'
                for row in cluster: mapping[row['label']] = name
                descriptions.append(dict(parameter=name, site_index=site, ligand=ligand,
                    reference_distance_range=[cluster[0]['reff'],cluster[-1]['reff']],
                    path_labels=[r['label'] for r in cluster],unweighted_degeneracy=sum(r['degen'] for r in cluster)))
    review = dict(schema_version=VERSION, geometry_maximum_span_A=GEOMETRY_SPAN_A,
        primary_site_span_A=PRIMARY_SPAN_A, groups=descriptions,
        outer_SS_and_MS='ss * Reff / global generated SS reference; explicit shared effective variance',
        MS_transfer='No SS-to-MS covariance transfer; retained MS keep independent declared empirical outer law',
        interpretation='Conditional effective path variances; no correlated phonon or atomic covariance claim')
    review['sha256'] = hashlib.sha256(json.dumps(review,sort_keys=True).encode()).hexdigest()
    return mapping, review

def attach(inventory):
    mapping, review = groups(inventory)
    for row in inventory:
        row['primary_shell_variance_parameter'] = mapping.get(row['label'])
    return review

def disorder_coefficients(rows, reference):
    result = []
    for row in rows:
        if 'primary_shell_variance_parameter' not in row:
            raise ValueError('Missing full-inventory primary shell assignment')
        name = row['primary_shell_variance_parameter']
        if name is not None and row['nleg'] != 2:
            raise ValueError('MS must never use a primary SS shell variance')
        result.append({name:1.} if name is not None else {'ss':row['reff']/reference})
    return result

def review_fit(fit):
    mapping, review = groups(fit['path_inventory'])
    hard = []
    inventory = {r['label']:r for r in fit['path_inventory']}
    from .quantities import linear_coefficients
    selected = fit.get('shells',[]) + fit.get('multiple_scattering_paths',[])
    labels = {r['path_label'] for r in selected}
    if set(mapping) - labels:
        hard.append('primary_SS_shell_coverage_incomplete')
    reference = min(r['reff'] for r in fit['path_inventory'] if r['nleg']==2)
    for row in selected:
        source = inventory[row['path_label']]
        name = mapping.get(source['label'])
        expected = {name:1.} if name is not None else {'ss':source['reff']/reference}
        actual = linear_coefficients(row['parameter_expressions']['sigma2'],list(fit['params']))
        if actual is None or set(actual)!=set(expected) or any(not math.isclose(actual[n],expected[n],rel_tol=1e-10,abs_tol=1e-12) for n in expected):
            hard.append('primary_SS_or_outer_MS_variance_law_mismatch:'+row['path_label'])
    return dict(status='reject' if hard else 'conditional_definition_consistent',hard_failures=hard,definition=review)
