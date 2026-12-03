"""Additional identifiability notes; does not loosen the physical gate."""
import math
from .integrity import CORRELATION_THRESHOLD, finite
from .covariance import validate_covariance
from .quantities import linear_coefficients


def identifiability_design(fit):
    """Exact rank of the model's linear disorder expressions, not data Fisher information."""
    import numpy as np
    names=sorted(n for n in (fit.get('params') or {}) if n.startswith(('u_','ss_')) or n=='ss')
    paths=(fit.get('shells') or [])+(fit.get('multiple_scattering_paths') or [])
    if not names or not paths:
        return dict(status='not_assessable',reason='No supported linear disorder parameters/paths')
    coefficients=[linear_coefficients((s.get('parameter_expressions') or {}).get('sigma2'),names) for s in paths]
    if any(c is None for c in coefficients):
        return dict(status='not_assessable',reason='Missing or nonlinear disorder expressions',parameters=names)
    design=np.array([[c.get(n,0.) for n in names] for c in coefficients]);rank=int(np.linalg.matrix_rank(design))
    return dict(status='rank_deficient' if rank<len(names) else 'full_algebraic_rank',parameters=names,
                rank=rank,columns=len(names),nullity=len(names)-rank,
                scope='Algebraic model expressions only; full rank does not establish sensitivity, noise robustness or independent-point adequacy.')


def fitted_path_tail(fit):
    """Check the omitted generated paths again at fitted, not nominal, parameters."""
    import numpy as np
    from larch.xafs import feffpath,path2chi,feffit_transform
    from .scientific_fit import r_slice,bond_length_coefficients
    cfg=fit['scientific_model'];p=fit['params'];inventory=fit['path_inventory']
    selected={s['path_label'] for s in fit['shells']+fit['multiple_scattering_paths']}
    omitted=[r for r in inventory if r['label'] not in selected and (r['nleg']==2 or
             (cfg['paths']=='ss_ms' and r['nleg']<=cfg['max_ms_legs']))]
    k=np.array(fit['curves']['model_k']);total=np.zeros_like(k)
    ref=min(r['reff'] for r in inventory if r['nleg']==2)
    for row in omitted:
        dc=dict(dr=row['reff']/ref) if cfg.get('distance_model','isotropic')=='isotropic' else bond_length_coefficients(row['geometry'],ref)
        if not all(n in p for n in dc): return dict(status='not_assessable',reason='Unselected bond class has no fitted parameter')
        dr=sum(p[n]*v for n,v in dc.items())
        if cfg['disorder']=='linear': ss=p['ss']*row['reff']/ref
        elif cfg['disorder']=='pair_variances':
            from .model_design import pair_name
            if row['nleg'] != 2: return dict(status='not_assessable',reason='Pair variances cannot be transferred to MS')
            name=pair_name(row)
            if name not in p: return dict(status='not_assessable',reason='Unselected chemical pair has no fitted variance')
            ss=p[name]
        elif cfg['disorder']=='primary_shell_variances':
            from .primary_shells import disorder_coefficients
            coefficients=disorder_coefficients([row],ref)[0]
            if not all(n in p for n in coefficients):
                return dict(status='not_assessable',reason='Omitted path requires an unfitted declared shell/outer variance')
            ss=sum(v*p[n] for n,v in coefficients.items())
        elif cfg['disorder'] in ['independent_atoms','axial']:
            coefficients=row['displacement_coefficients' if cfg['disorder']=='independent_atoms' else 'axial_coefficients']
            if not all(n in p for n in coefficients): return dict(status='not_assessable',reason='Unselected element has no fitted displacement')
            ss=sum(v*p[n] for n,v in coefficients.items())
        else:
            # Debye tail checking is intentionally explicit; do not turn a
            # costly exploratory model into a hidden tool-time loop.
            return dict(status='not_assessable',reason='Debye tail requires a separate convergence calculation')
        path=feffpath(row['file'],s02=p['amp']*row['site_weight'],e0=p['del_e0'],deltar=dr,sigma2=ss)
        path2chi(path,k=k);total+=path.chi
    t=feffit_transform(kmin=fit['k_window'][0],kmax=fit['k_window'][1],kweight=fit['kweight'],
                       rmin=fit['r_window'][0],rmax=fit['r_window'][1],window='hanning')
    data=np.interp(k,fit['curves']['data_k'],fit['curves']['data_chi'])
    norm=float(np.linalg.norm(t.fftf(total)[r_slice(t)])/np.linalg.norm(t.fftf(data)[r_slice(t)]))
    return dict(status='checked',omitted_complex_norm_over_data=norm,n_omitted=len(omitted),
                screening_tolerance=cfg['omitted_norm_tolerance'],
                scope='Generated finite inventory only; does not cover paths pruned internally by FEFF')


def model_review(fit):
    notes=[];hard=[]
    p=fit.get('params') or {};errors=fit.get('parameter_errors') or {}
    for name,value in p.items():
        if not finite(value):
            hard.append('nonfinite_parameter:'+name)
            continue
        if name.startswith('u_') and value<1e-8: notes.append('atomic_displacement_at_lower_boundary:'+name)
        if name.startswith('ss_') and value<1e-8: notes.append('pair_variance_at_lower_boundary:'+name)
        if name=='theta' and (value<50.5 or value>1999.5): notes.append('Debye_temperature_at_search_boundary')
        if errors.get(name) is None: notes.append('uncertainty_unavailable:'+name)
    cov=fit.get('parameter_covariance') or {};matrix=cov.get('matrix');names=cov.get('names',[])
    if fit.get('uncertainty_version') and cov.get('status')!='available':
        notes.append('covariance_unavailable:'+str(cov.get('reason','unknown')))
    checked=validate_covariance(cov,errors,list(p))
    if checked['status']=='invalid': hard.extend(checked['reasons'])
    elif checked['status']=='unavailable': notes.append('covariance_unavailable:'+','.join(checked['reasons']))
    correlations=[]
    if checked['status']=='available':
        for i in range(len(names)):
            for j in range(i+1,len(names)):
                if matrix[i][i]>0 and matrix[j][j]>0:
                    r=matrix[i][j]/math.sqrt(matrix[i][i]*matrix[j][j])
                    if abs(r)>=CORRELATION_THRESHOLD: correlations.append(dict(a=names[i],b=names[j],r=r))
    if correlations: notes.append('strong_parameter_correlation')
    tail=fit.get('fitted_path_tail')
    if tail and tail.get('status')!='checked': notes.append('postfit_path_tail_not_assessable')
    elif tail and finite(tail.get('omitted_complex_norm_over_data')) and tail['omitted_complex_norm_over_data']>(fit.get('scientific_model') or {}).get('omitted_norm_tolerance',.01):
        notes.append('omitted_fitted_paths_exceed_screening_tolerance')
    from .quantities import calibration_status
    calibration=calibration_status(fit)
    if calibration['status']=='invalid': notes.append('calibration_invalid:'+calibration['reason'])
    for row in fit.get('multiple_scattering_paths',[]):
        if row.get('coordination_number') is not None: hard.append('MS_must_not_have_coordination_number')
        if row.get('sigma2',0)<0: hard.append('negative_MS_sigma2')
        reff=row.get('R_eff_crystal',0)
        if reff and abs(row.get('delta_R',0))/reff>.05: hard.append('MS_path_dilation_exceeds_5_percent')
    if (fit.get('structure') or {}).get('site_mode')=='all' and len(fit['structure'].get('sites',[]))>1:
        notes.append('site_weights_fixed_by_CIF_not_measured')
    design=identifiability_design(fit)
    if design['status']=='rank_deficient': notes.append('disorder_parameters_algebraically_nonidentifiable')
    elif design['status']=='not_assessable': notes.append('disorder_design_rank_not_assessable')
    primary_review=None
    if (fit.get('scientific_model') or {}).get('disorder')=='primary_shell_variances':
        from .primary_shells import review_fit
        try: primary_review=review_fit(fit)
        except (KeyError,ValueError,TypeError) as exc:
            primary_review=dict(status='reject',hard_failures=['primary_shell_definition_invalid:'+str(exc)])
        hard.extend(primary_review['hard_failures'])
        notes.append('primary_SS_variances_are_conditional_not_atomic_covariances')
    return dict(status='reject' if hard else ('needs_review' if notes else 'no_additional_flags'),
                hard_failures=sorted(set(hard)),notes=sorted(set(notes)),high_correlations=correlations,
                correlation_threshold=CORRELATION_THRESHOLD,disorder_identifiability=design,
                covariance_check=checked,
                calibration_status=calibration['status'],
                path_tail_tolerance=(fit.get('scientific_model') or {}).get('omitted_norm_tolerance',.01),
                primary_shell_variance_review=primary_review,
                distance_constraint=(fit.get('scientific_model') or {}).get('distance_model'),
                cause_attribution='Not established by residuals, warnings or reference deviations alone.')
