"""Quantity definitions and conditional uncertainty; never infer a reference truth.

An amplitude proxy is not an independently calibrated coordination number.
Split distances are exported as components and a *defined* CIF-weighted mean;
the latter is not silently substituted for a single-distance reference.
"""
import ast
import math
import numpy as np
from .integrity import finite

VERSION = 'quantity-contract-3.3-explicit-standard-and-unavailable-CN'


def linear_coefficients(expression, names):
    """Differentiate an explicitly linear expression without evaluating code."""
    def walk(node):
        if isinstance(node, ast.Constant) and finite(node.value):
            return float(node.value), {}
        if isinstance(node, ast.Name) and node.id in names:
            return 0., {node.id: 1.}
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.USub, ast.UAdd)):
            c, g = walk(node.operand); sign = -1 if isinstance(node.op, ast.USub) else 1
            return sign*c, {n:sign*v for n,v in g.items()}
        if isinstance(node, ast.BinOp):
            a, ga = walk(node.left); b, gb = walk(node.right)
            if isinstance(node.op, (ast.Add, ast.Sub)):
                sign = -1 if isinstance(node.op, ast.Sub) else 1
                return a+sign*b, {n:ga.get(n,0)+sign*gb.get(n,0) for n in ga.keys()|gb.keys()}
            if isinstance(node.op, ast.Mult) and not (ga and gb):
                return a*b, {n:b*ga.get(n,0)+a*gb.get(n,0) for n in ga.keys()|gb.keys()}
            if isinstance(node.op, ast.Div) and not gb and b:
                return a/b, {n:v/b for n,v in ga.items()}
        raise ValueError('not an explicitly linear parameter expression')
    try:
        if finite(expression): return {}
        _, result = walk(ast.parse(expression, mode='eval').body)
        return result if all(finite(v) for v in result.values()) else None
    except (ValueError, TypeError, SyntaxError, ZeroDivisionError):
        return None


def conditional_se(coefficients, covariance):
    from .covariance import propagate
    return propagate(coefficients, covariance)


def validate_calibration(record, absorber=None, edge=None):
    """Validate a host-provided review record, not the truth of its experiment."""
    if not isinstance(record,dict): raise ValueError('Calibration must be an external review record')
    for key in ('id','source','reviewed_by','absorber','edge','reference_exafs_sha256'):
        if not isinstance(record.get(key),str) or not record[key].strip(): raise ValueError('Missing calibration '+key)
    if record.get('review_status')!='reviewed' or record.get('independent_of_sample') is not True:
        raise ValueError('Calibration requires reviewed provenance and independence from this sample')
    if len(record['reference_exafs_sha256'])!=64 or any(c not in '0123456789abcdef' for c in record['reference_exafs_sha256'].lower()):
        raise ValueError('Calibration reference spectrum requires a SHA256 identity')
    if record.get('standard_cn_confirmed') is not True or record.get('transferability_confirmed') is not True:
        raise ValueError('Calibration standard coordination and transferability must be independently reviewed')
    if not finite(record.get('value')) or record['value']<=0: raise ValueError('Calibration value must be positive and finite')
    se=record.get('standard_error')
    if se is not None and (not finite(se) or se<0): raise ValueError('Invalid calibration standard error')
    if absorber is not None and record['absorber']!=absorber: raise ValueError('Calibration absorber mismatch')
    if edge is not None and record['edge']!=edge: raise ValueError('Calibration edge mismatch')
    return record


def calibration_status(fit):
    cfg=fit.get('scientific_model') or {};record=cfg.get('calibration_record')
    provisional=cfg.get('conditional_calibration_record')
    if provisional is not None:
        try:
            if record is not None: raise ValueError('Conflicting calibration records')
            from .calibration import validate_candidate
            provenance=fit.get('input_provenance') or {}
            if not fit.get('absorber') or not fit.get('edge') or not fit.get('fit_protocol'):
                raise ValueError('Conditional calibration requires absorber, edge and protocol identity')
            if not provenance.get('exafs_sha256') or not provenance.get('cif_sha256'):
                raise ValueError('Conditional calibration requires sample input identities')
            validate_candidate(provisional,absorber=fit.get('absorber'),edge=fit.get('edge'),
                protocol=fit.get('fit_protocol'),config=cfg,sample_sha=provenance['exafs_sha256'],cif_sha=provenance['cif_sha256'])
            if not math.isclose(fit.get('s02_fixed',cfg.get('fit_s02')),provisional['value'],rel_tol=1e-10):
                raise ValueError('Applied denominator differs from conditional calibration')
        except (ValueError,TypeError) as e:return dict(status='invalid',reason=str(e))
        return dict(status='provisional_external',record=provisional,
            scope='Numerically checked foil candidate; standard identity and experimental transferability unconfirmed. Not independent CN accuracy.')
    if record is None: return dict(status='unavailable',reason='No independently reviewed calibration record; fixed numeric S02 alone is insufficient.')
    try:
        if not fit.get('absorber') or not fit.get('edge'): raise ValueError('Fit absorber/edge identity is missing')
        validate_calibration(record,fit.get('absorber'),fit.get('edge'))
        sample_hash=(fit.get('input_provenance') or {}).get('exafs_sha256')
        if not sample_hash or sample_hash.lower()==record['reference_exafs_sha256'].lower():
            raise ValueError('Missing sample identity or self-calibration is not independent')
        value=fit.get('s02_fixed',cfg.get('fit_s02'))
        if not finite(value) or not math.isclose(value,record['value'],rel_tol=1e-10):
            raise ValueError('Calibration value does not match the applied amplitude denominator')
    except (ValueError,TypeError) as e: return dict(status='invalid',reason=str(e))
    return dict(status='declared_reviewed_external',record=record,
                scope='Host review declaration; software does not independently verify the calibration experiment.')


def amplitude_ratio_uncertainty(degeneracy, amplitude, amplitude_se, s02, s02_se):
    fit_se=abs(degeneracy/s02)*amplitude_se if finite(amplitude_se) and amplitude_se>=0 else None
    cal_se=abs(degeneracy*amplitude/s02**2)*s02_se if finite(s02_se) and s02_se>=0 else None
    return dict(fit_standard_error=fit_se,calibration_standard_error=cal_se,
        standard_error=math.hypot(fit_se,cal_se) if fit_se is not None and cal_se is not None else None)


def quantity_summary(fit, band=.3):
    if not finite(band) or band<=0: raise ValueError('Sphere band must be positive and finite')
    shells=[s for s in fit.get('shells',[]) if s.get('nleg',2)==2 and s.get('scattering_type','single')=='single']
    valid=[s for s in shells if finite(s.get('R_eff_crystal')) and s['R_eff_crystal']>0]
    covariance=fit.get('parameter_covariance') or {};names=list((fit.get('params') or {}).keys())
    from .covariance import validate_covariance
    if validate_covariance(covariance,fit.get('parameter_errors') or {},names)['status']!='available': covariance={}
    cal=calibration_status(fit);amp=fit.get('effective_amplitude',fit.get('amplitude_S02'))
    amp_se=(fit.get('parameter_errors') or {}).get('amp',fit.get('amplitude_err'))
    groups=[]
    for ligand in sorted({s.get('backscatterer','?') for s in valid}):
        matching=[s for s in valid if s.get('backscatterer','?')==ligand]
        by_site={}
        for row in matching: by_site.setdefault(row.get('site_index'),[]).append(row)
        members=[];site_spheres=[]
        for site,rows in by_site.items():
            nearest=min(s['R_eff_crystal'] for s in rows)
            chosen=[s for s in rows if s['R_eff_crystal']<=nearest+band]
            members.extend(chosen)
            site_spheres.append(dict(site_index=site,nearest_cif_distance=nearest,
                path_labels=[s.get('path_label') for s in chosen],
                site_weight=chosen[0].get('site_weight',1. if len(by_site)==1 else None),
                weighted_crystal_coordination=sum(s['crystal_degeneracy'] for s in chosen)
                    if all(finite(s.get('crystal_degeneracy')) for s in chosen) else None,
                weighting='crystal_degeneracy already includes site weight; do not multiply twice'))
        weights=[s.get('crystal_degeneracy') for s in members]
        weighting_ok=all(finite(w) and w>0 for w in weights)
        weight_sum=sum(weights) if weighting_ok else None
        components=[];gradient={};can_propagate=True
        for s,w in zip(members,weights):
            coeff=linear_coefficients((s.get('parameter_expressions') or {}).get('deltar'),names)
            if coeff is None: can_propagate=False
            elif weighting_ok:
                for n,v in coeff.items(): gradient[n]=gradient.get(n,0)+w/weight_sum*v
            components.append(dict(path_label=s.get('path_label'),site_index=s.get('site_index'),ligand=ligand,
                cif_distance=s['R_eff_crystal'],value=s.get('bond_length_fit'),conditional_standard_error=s.get('bond_length_err'),
                cif_weight=w,gradient=coeff))
        mean=sum(w*s['bond_length_fit'] for w,s in zip(weights,members))/weight_sum if weighting_ok and all(finite(s.get('bond_length_fit')) for s in members) else None
        proxy=sum(s['coordination_number'] for s in members) if all(finite(s.get('coordination_number')) for s in members) else None
        cn=dict(status='not_assessable',kind='amplitude_proxy',proxy_value=proxy,value=None,standard_error=None,
                reason='Uncalibrated amplitude proxy cannot score independent coordination accuracy.')
        if (fit.get('scientific_model') or {}).get('audit_role')=='calibration_standard' and fit.get('s02_method')=='fixed_CIF_standard_amplitude':
            cn.update(kind='fixed_CIF_standard',proxy_value=None,reference_value=weight_sum,
                reason='Standard CN is a fixed CIF model input; it is not estimated from the foil spectrum.')
        if cal['status'] in {'declared_reviewed_external','provisional_external'} and weighting_ok and finite(amp):
            record=cal['record'];s02=record['value'];se=record.get('standard_error')
            errors=amplitude_ratio_uncertainty(weight_sum,amp,amp_se,s02,se)
            reviewed=cal['status']=='declared_reviewed_external'
            cn.update(status='conditional' if reviewed else 'conditional_provisional',kind='calibrated_amplitude_ratio',value=weight_sum*amp/s02,**errors,
                independently_assessable=reviewed,
                reason='Conditional on fixed CIF multiplicities and '+('reviewed' if reviewed else 'provisional')+' foil S02; not free per-shell occupancy refinement.',
                uncertainty_scope='Fit amplitude plus calibration SE assuming independence; excludes structural and preprocessing systematics.',calibration_id=record['id'])
        groups.append(dict(ligand=ligand,band_A=band,components=components,cn=cn,
            sphere_definition='per_site_ligand_nearest_plus_band_then_fixed_site_weighted_sum',
            site_spheres=site_spheres,
            distance=dict(single_value=components[0]['value'] if len(components)==1 else None,
                cif_weighted_mean=mean,conditional_standard_error=conditional_se(gradient,covariance) if can_propagate and weighting_ok else None,
                definition='CIF-degeneracy-weighted mean of each site first sphere; degeneracies include fixed site weights, not measured populations.',
                gradient=gradient if can_propagate and weighting_ok else None,
                reference_match_required=True)))
    return dict(version=VERSION,calibration=cal,groups=groups,
                note='Component distances and defined weighted means are descriptive outputs. A reviewed reference with the same definition is required for scoring.')
