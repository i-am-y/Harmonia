"""Auditable EXAFS path selection and constrained SS/MS models.

No learned policy, benchmark truth, sample-name heuristic, or gate threshold
is used to select paths or optimize parameters. Results retain model assumptions.
"""
from __future__ import annotations
import hashlib
import json
import copy
import time
from pathlib import Path
import tempfile
import numpy as np

_SITE_CACHE = {}
_SITE_RECEIPTS = {}
DEFAULTS = dict(paths='ss', disorder='linear', sites='first', candidate_rmax=6.,
                max_ms_legs=4, threshold=.005, omitted_norm_tolerance=.01,
                reference_sigma2=.003, temperature=300., fit_s02=None,
                edge_step_scale=1., e0=None, pre1=None, pre2=None,
                norm1=None, norm2=None, norm_order=None,max_nfev=400,distance_model='isotropic',
                data_kind=None, energy_unit=None, axis_policy=None,calibration_record=None,
                conditional_calibration_record=None,calibration_policy='auto_conditional',calibration_registry_path=None,
                calibration_standard=None,calibration_cache_dir=None,
                audit_profile='reference_structure_v1',audit_role='target_sample',standard_cn_fixed=False,
                identifiability_policy='reject',allowed_model_ids=None,feff_timeout_seconds=600.,
                feff_engine_policy='feff8l_then_feff6l', requested_quantities=['bond_length'],
                strict_fit_window=False, bounded_fit_profile=None)


def digest(path): return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def r_slice(t):
    return slice(int(max(0,.01+t.rmin/t.rstep)),int(min(t.nfft/2,.01+t.rmax/t.rstep)))


def displacement_coefficients(geometry, mode='species', axis=(0.,0.,1.)):
    """Variance of half total path length for independent atomic displacements.

    Repeated visits to one atom share a displacement: sum that atom's vector
    derivatives BEFORE squaring. g_i=0.5*(e_i,previous + e_i,next).
    This includes geometric focusing cancellation but assumes no interatom
    displacement covariance. It is not a correlated Debye model.
    """
    xyz=np.array([list(map(float,g[-3:])) for g in geometry])
    axis=np.asarray(axis,dtype=float);axis=axis/np.linalg.norm(axis)
    accum={}
    for i,g in enumerate(geometry):
        delta=np.zeros(3)
        for j in [(i-1)%len(xyz),(i+1)%len(xyz)]:
            vec=xyz[i]-xyz[j];length=np.linalg.norm(vec)
            if length<1e-8: raise ValueError('Zero-length leg in FEFF path geometry')
            delta += .5*vec/length
        key=(str(g[0]),*np.round(xyz[i],5))
        accum[key]=accum.get(key,np.zeros(3))+delta
    coeff={}
    for key,g in accum.items():
        if mode=='axial':
            axial=float(np.dot(g,axis)**2)
            coeff['u_c']=coeff.get('u_c',0.)+axial
            coeff['u_ab']=coeff.get('u_ab',0.)+max(0.,float(np.dot(g,g))-axial)
        else:
            name='u_'+key[0]
            coeff[name]=coeff.get(name,0.)+float(np.dot(g,g))
    return {k:v for k,v in coeff.items() if v>1e-12}


def bond_length_coefficients(geometry, reference):
    """Half-perimeter derivative for a fractional dilation of each bond class.

    Equal bond-class strains reduce to isotropic dilation. This is path-length
    bookkeeping, not a reconstruction of independently refined atomic positions.
    """
    coefficients={}
    for i,g in enumerate(geometry):
        nxt=geometry[(i+1)%len(geometry)]
        name='dr_'+'_'.join(sorted([str(g[0]),str(nxt[0])]))
        length=float(np.linalg.norm(np.asarray(g[-3:],float)-np.asarray(nxt[-3:],float)))
        coefficients[name]=coefficients.get(name,0.)+length/(2*reference)
    return coefficients


def absorber_sites(cif, absorber):
    from larch.xrd.structure2feff import read_structure
    from pymatgen.symmetry.analyzer import SpacegroupAnalyzer
    struct=read_structure(Path(cif).read_text(encoding='utf-8'),fmt='cif')
    if not struct.is_ordered: raise ValueError('Partially occupied CIF needs an explicit ensemble model')
    indices=[i for i,s in enumerate(struct) if s.specie.symbol==absorber]
    if not indices: raise ValueError('Absorber is absent from CIF')
    sym=SpacegroupAnalyzer(struct,symprec=.01).get_symmetrized_structure()
    groups=[g for g in sym.equivalent_indices if g[0] in indices]
    sites=[dict(site_index=int(g[0])+1,multiplicity=len(g),weight=len(g)/len(indices)) for g in groups]
    return sites,struct


def inventory(a, cfg, backend):
    from .feff_generation import generate_for_site, validate_policy
    engine_policy = validate_policy(cfg.get('feff_engine_policy', 'feff8l'))
    sites,struct=absorber_sites(a['cif_path'],a['absorber'])
    if cfg['sites']=='first':
        # Preserve the default absorber choice of structure2feffinp.
        i=next(i for i,s in enumerate(struct) if s.specie.symbol==a['absorber'])
        sites=[dict(site_index=i+1,multiplicity=1,weight=1.)]
    elif cfg['sites']!='all': raise ValueError('sites must be first or all')
    rows=[]; generation_receipts=[]
    for site in sites:
        key=(digest(a['cif_path']),a['absorber'],a['edge'],site['site_index'],cfg['candidate_rmax'],engine_policy)
        if key not in _SITE_CACHE:
            work,receipt=generate_for_site(a,cfg,site)
            _SITE_CACHE[key]=work
            _SITE_RECEIPTS[key]=receipt
        work=_SITE_CACHE[key]
        receipt=_SITE_RECEIPTS[key]
        generation_receipts.append(receipt)
        for f,p in backend._load_feffpaths(work):
            if float(p.reff)>cfg['candidate_rmax']: continue
            geom=[list(g) for g in p.geom]
            rows.append(dict(file=f,path_file=Path(f).name,
                label=f"site{site['site_index']}_{Path(f).stem}",reff=float(p.reff),
                path_sha256=digest(f),feff_engine=receipt['selected_engine'],
                feff_input_sha256=receipt['selected_input_sha256'],
                nleg=backend._nlegs(p),degen=float(p.degen),
                backscatterer=backend._backscatterer_of(p),geometry=geom,
                site_index=site['site_index'],site_weight=site['weight'],
                displacement_coefficients=displacement_coefficients(geom),
                axial_coefficients=displacement_coefficients(geom,'axial',struct.lattice.matrix[2])))
    if not rows: raise ValueError('FEFF generated no paths')
    return rows,dict(sites=sites,site_mode=cfg['sites'],
        feff_generations=generation_receipts,
        weighting='CIF absorber multiplicity; equal per-absorber edge-step assumption',
        formula=struct.composition.reduced_formula,lattice=struct.lattice.as_dict())


def process(a,cfg,backend):
    from larch.xafs import autobk
    from larch import Group
    from .reader import read_xas_group
    g,kind=read_xas_group(a['exafs_path'],energy_col=a.get('energy_col',0),
        mu_col=a.get('mu_col',-1),mu_mode=a.get('mu_mode','direct'),
        i0_col=a.get('i0_col',1),it_col=a.get('it_col',2),data_kind=cfg['data_kind'],
        energy_unit=cfg['energy_unit'],axis_policy=cfg['axis_policy'])
    if kind=='mu':
        pre_kws={k:cfg[k] for k in ['pre1','pre2','norm1','norm2'] if cfg[k] is not None}
        if cfg['norm_order'] is not None: pre_kws['nnorm']=cfg['norm_order']
        autobk(g.energy,g.mu,group=g,rbkg=a['rbkg'],kweight=a['kweight'],
               e0=cfg['e0'],pre_edge_kws=pre_kws or None)
    scale=float(cfg['edge_step_scale'])
    if not np.isfinite(scale) or scale<=0: raise ValueError('edge_step_scale must be positive')
    data=Group(k=np.array(g.k),chi=np.array(g.chi)/scale)
    if not np.all(np.isfinite(data.k)) or not np.all(np.isfinite(data.chi)):
        raise ValueError('Nonfinite processed EXAFS data')
    if np.any(np.diff(data.k)<=0): raise ValueError('k grid must be strictly increasing')
    info=dict(kind=kind,e0=float(g.e0) if hasattr(g,'e0') else None,
              edge_step=float(g.edge_step) if hasattr(g,'edge_step') else None,
              edge_step_scale=scale,rbkg=a['rbkg'],kweight_autobk=a['kweight'])
    info['read_provenance']=g.read_provenance
    details=getattr(g,'pre_edge_details',None)
    if details is not None:
        info['normalization_parameters']={k:float(getattr(details,k)) for k in
            ['pre1','pre2','norm1','norm2','nnorm'] if getattr(details,k,None) is not None}
    if kind=='mu':
        info.update(energy=np.asarray(g.energy).tolist(),mu=np.asarray(g.mu).tolist(),
                    norm=np.asarray(g.norm).tolist(),bkg=np.asarray(g.bkg).tolist())
    return data,info


def select_paths(rows,data,a,cfg):
    from larch.xafs import feffpath,path2chi,feffit_transform
    if cfg['paths'] not in ['ss','ss_ms']: raise ValueError('paths must be ss or ss_ms')
    trans=feffit_transform(kmin=a['kmin'],kmax=a['kmax'],kweight=a['kweight'],
                          rmin=a['rmin'],rmax=a['rmax'],window='hanning')
    k=np.arange(0,max(20.,max(data.k))+.025,.05)
    dn=np.linalg.norm(trans.fftf(np.interp(k,data.k,data.chi))[r_slice(trans)])
    if not np.isfinite(dn) or dn<=1e-12: raise ValueError('No finite EXAFS signal in fit window')
    candidates=[r for r in rows if r['nleg']==2 or
                (cfg['paths']=='ss_ms' and 2<r['nleg']<=cfg['max_ms_legs'])]
    reference=min(r['reff'] for r in rows if r['nleg']==2)
    contributions={}
    for row in candidates:
        fp=feffpath(row['file'],s02=.8*row['site_weight'],e0=0.,deltar=0.,
                    sigma2=cfg['reference_sigma2']*row['reff']/reference)
        path2chi(fp,k=k)
        c=trans.fftf(fp.chi)[r_slice(trans)]
        row['selection_norm_over_data']=float(np.linalg.norm(c)/dn)
        contributions[row['label']]=c
    # Keep each site's entire first SS sphere even near a window boundary.
    nearest={s:min(r['reff'] for r in candidates if r['site_index']==s and r['nleg']==2)
             for s in {r['site_index'] for r in candidates}}
    chosen=[r for r in candidates if r['selection_norm_over_data']>=cfg['threshold'] or
            (r['nleg']==2 and r['reff']<=nearest[r['site_index']]+.3)]
    omitted=[r for r in candidates if r not in chosen]
    # Many individually weak paths can add coherently: check their complex sum.
    while omitted:
        norm=float(np.linalg.norm(sum((contributions[r['label']] for r in omitted),
                                     np.zeros_like(next(iter(contributions.values())))))/dn)
        if norm<=cfg['omitted_norm_tolerance']: break
        largest=max(omitted,key=lambda r:r['selection_norm_over_data'])
        chosen.append(largest);omitted.remove(largest)
    tail=float(np.linalg.norm(sum((contributions[r['label']] for r in omitted),
               np.zeros_like(next(iter(contributions.values())))))/dn) if omitted else 0.
    chosen.sort(key=lambda r:(r['site_index'],r['reff'],r['label']))
    return chosen,dict(method='complex_FT_contribution_v1',threshold=cfg['threshold'],
        omitted_complex_norm_over_data=tail,n_candidates=len(candidates),n_selected=len(chosen),
        n_ss=sum(r['nleg']==2 for r in chosen),n_ms=sum(r['nleg']>2 for r in chosen),
        candidate_rmax=cfg['candidate_rmax'],max_ms_legs=cfg['max_ms_legs'],
        first_sphere_preserved=True,nominal_sigma2=cfg['reference_sigma2'],
        boundary_note='Finite FEFF inventory; default FEFF importance pruning remains active')


def optimize(data,rows,a,cfg,start,physical=None):
    from larch import Group
    from larch.xafs import feffpath,feffit,feffit_transform,feffit_dataset
    from larch.fitting import param_group,guess
    ref=min(r['reff'] for r in rows if r['nleg']==2)
    from .model_design import preflight as design_preflight
    distance_coeff,disorder_coeff,model_design=design_preflight(rows,cfg,ref)
    disorder=cfg['disorder']
    initial=start[3]/2 if disorder in ('independent_atoms','axial') else start[3]
    distance_names=sorted({n for c in distance_coeff for n in c})
    if physical is not None:
        from .bounded_fit import initial_parameters
        pars=initial_parameters(cfg,physical,start,initial,distance_names)
    else:
        pars=param_group(amp=guess(start[0],min=0),del_e0=guess(start[1]))
        for name in distance_names:
            setattr(pars,name,guess(start[2]))
        if disorder_coeff is not None:
            for name in sorted({n for c in disorder_coeff for n in c}):
                setattr(pars,name,guess(initial,min=0))
        elif disorder=='debye':
            pars.theta=guess(300.,min=50,max=2000)
        else:
            raise ValueError('Unknown disorder model')
    nvar=sum(1 for p in vars(pars).values() if getattr(p,'vary',False))
    from .scientific_protocol import budget,budget_failure,ScientificInputError
    parameter_budget=budget(a,nvar)
    if not parameter_budget['sufficient']: raise ScientificInputError(budget_failure(parameter_budget))
    paths=[]
    for i,(row,dr_coeff) in enumerate(zip(rows,distance_coeff)):
        if disorder_coeff is not None:
            ss=' + '.join(f'{value:.14g} * {name}' for name,value in disorder_coeff[i].items())
        else: ss=f"sigma2_debye({float(cfg['temperature'])}, theta)"
        paths.append(feffpath(row['file'],label=row['label'],
            s02=f"amp * {row['site_weight']:.14g}",e0='del_e0',
            deltar=' + '.join(f'{v:.14g} * {n}' for n,v in dr_coeff.items()),sigma2=ss))
    tr=feffit_transform(kmin=a['kmin'],kmax=a['kmax'],kweight=a['kweight'],
                       rmin=a['rmin'],rmax=a['rmax'],window='hanning')
    ds=feffit_dataset(data=Group(k=data.k.copy(),chi=data.chi.copy()),paths=paths,transform=tr)
    if physical is not None and physical['coupled']:
        from .bounded_fit import coupled_feffit
        result=coupled_feffit(pars,ds,physical,int(cfg['max_nfev']))
    else:
        result=feffit(pars,ds,max_nfev=int(cfg['max_nfev']))
    observed=tr.fftf(np.interp(ds.model.k,data.k,data.chi))[r_slice(tr)]
    model=tr.fftf(ds.model.chi)[r_slice(tr)]
    rf=float(np.vdot(observed-model,observed-model).real/np.vdot(observed,observed).real)
    if abs(rf-result.rfactor)>1e-8: raise RuntimeError('Exported-curve residual verification failed')
    names=list(result.var_names);p=result.params
    values={n:float(p[n].value) for n in names}
    errors={n:float(p[n].stderr) if p[n].stderr is not None and np.isfinite(p[n].stderr) else None for n in names}
    from .fit_uncertainty import covariance_for_errors,propagated_error,VERSION as UNCERTAINTY_VERSION
    covariance=covariance_for_errors(result,names,errors)
    shellrows=[];msrows=[]
    s02=cfg['fit_s02']
    for i,(row,path,dr_coeff) in enumerate(zip(rows,ds.paths.values(),distance_coeff)):
        pv=path.path_paramvals()
        deg=row['degen']*row['site_weight']
        out=dict(path_file=row['path_file'],path_label=row['label'],nleg=row['nleg'],
            site_index=row['site_index'],site_weight=row['site_weight'],
            backscatterer=row['backscatterer'],R_eff_crystal=row['reff'],
            delta_R=float(pv['deltar']),bond_length_fit=row['reff']+float(pv['deltar']),
            sigma2=float(pv['sigma2']),crystal_degeneracy=deg,
            unweighted_path_degeneracy=row['degen'],geometry=row['geometry'],
            parameter_expressions=dict(sigma2=path.sigma2,deltar=path.deltar,s02=path.s02))
        dr_error=propagated_error(dr_coeff,covariance)
        sigma_coeff=disorder_coeff[i] if disorder_coeff is not None else None
        out.update(delta_R_err=dr_error,bond_length_err=dr_error if row['nleg']==2 else None,
            sigma2_err=propagated_error(sigma_coeff,covariance) if sigma_coeff is not None else None,
            uncertainty_scope='conditional_model_fit_only',
            uncertainty_note='Reference geometry fixed; boundary constraints and systematic uncertainty are not represented by symmetric standard errors.',
            sigma2_uncertainty_method='linear_full_covariance' if sigma_coeff is not None else 'unavailable_nonlinear_Debye_propagation')
        if row['nleg']==2:
            fixed_standard=cfg.get('audit_role')=='calibration_standard' and cfg.get('standard_cn_fixed') is True
            out.update(coordination_number=deg if fixed_standard else deg*values['amp']/s02 if s02 is not None else None,
                coordination_number_err=None,
                delta_R_err=dr_error,
                cn_provenance='fixed_standard_CIF' if fixed_standard else 'effective_amplitude_proxy' if s02 is not None else 'uncalibrated_amplitude',
                cn_uncertainty_scope='not_an_independent_CN_measurement')
            shellrows.append(out)
        else:
            out.update(coordination_number=None,coordination_number_err=None,
                       cn_provenance='not_applicable_multiple_scattering')
            msrows.append(out)
    bounds={}
    if physical is not None:
        from .bounded_fit import constraint_record
        bounds['bounded_constraints']=constraint_record(cfg,physical,result,shellrows+msrows,
            initial_values={n:float(p[n].init_value) for n in names})
    feasible=bounds.get('bounded_constraints',{}).get('feasible',True)
    return dict(params=values,parameter_errors=errors,parameter_covariance=covariance,**bounds,
        uncertainty_version=UNCERTAINTY_VERSION,parameter_budget=parameter_budget,model_design=model_design,
        fit_ok=bool(result.success and feasible),fit_statistics=dict(r_factor=rf,
            reduced_chi_square=float(result.chi2_reduced),n_independent=float(result.n_independent),n_variables=int(result.nvarys)),
        rf_recomputed=rf,shells=shellrows,multiple_scattering_paths=msrows,
        curves=dict(data_k=data.k.tolist(),data_chi=data.chi.tolist(),
                    model_k=ds.model.k.tolist(),model_chi=ds.model.chi.tolist()),
        initial_values=list(start),nfev=int(result.nfev),optimizer_message=str(result.message))


def run_fit(arguments, config=None, backend=None):
    if backend is None:
        from . import backend
    cfg=dict(DEFAULTS,**(config or {}));a=dict(arguments)
    if cfg['disorder'] == 'primary_shell_variances' and cfg['distance_model'] == 'bond_types':
        raise ValueError('Primary-shell bond-distance combination is diagnostic-only and not released')
    if cfg['identifiability_policy'] not in ('reject','diagnostic_only'):
        raise ValueError('Unknown identifiability_policy')
    if not 0<cfg['threshold']<1 or not 0<cfg['omitted_norm_tolerance']<1:
        raise ValueError('Contribution thresholds must be between 0 and 1')
    if (not np.isfinite(cfg['candidate_rmax']) or cfg['candidate_rmax']<=0
        or type(cfg['max_ms_legs']) is not int or cfg['max_ms_legs']<3
        or type(cfg['max_nfev']) is not int or cfg['max_nfev']<20):
        raise ValueError('Invalid path or optimization limits')
    if cfg['fit_s02'] is not None and (not np.isfinite(cfg['fit_s02']) or cfg['fit_s02']<=0):
        raise ValueError('Fixed S02 must be positive and finite')
    defaults=dict(edge='K',rmin=1.,rmax=3.,kmin=2.,kmax=12.,kweight=2,rbkg=.8)
    a=dict(defaults,**a)
    for key in ['exafs_path','cif_path']: a[key]=backend.resolve_data_path(a[key])
    for key in ['rmin','rmax','kmin','kmax','rbkg']:
        a[key]=float(a[key])
        if not np.isfinite(a[key]): raise ValueError('Windows must be finite')
    if a['rmin']<0 or a['rmax']<=a['rmin']: raise ValueError('Invalid R window')
    rows,structure=inventory(a,cfg,backend)
    if cfg['disorder']=='primary_shell_variances':
        from .primary_shells import attach
        structure['primary_shell_variance_definition']=attach(rows)
    data,processing=process(a,cfg,backend)
    from .windows import checked_window
    windows=checked_window([a['kmin'],a['kmax']],[float(min(data.k)),float(max(data.k))],
        tolerance=0.0 if cfg['strict_fit_window'] else 0.2)
    a['kmin'],a['kmax']=windows['effective_k_window']
    selected,selection=select_paths(rows,data,a,cfg)
    # Common input/model failures must be found once before trial execution.
    from .model_design import preflight as design_preflight
    from .scientific_protocol import budget,budget_failure,ScientificInputError
    from .l1_contract import validate_requested_quantities
    cfg['requested_quantities']=list(validate_requested_quantities(cfg['requested_quantities']))
    if not selected or not any(r['nleg']==2 for r in selected):
        raise ValueError('Selected model requires at least one single-scattering reference path')
    reference=min(r['reff'] for r in selected if r['nleg']==2)
    _,disorder_coeff,design=design_preflight(selected,cfg,reference)
    nvar=2+len(design['distance']['parameters'])+len(design['disorder']['parameters'])
    physical=None
    if cfg['bounded_fit_profile'] is not None:
        from .bounded_fit import PROFILE, constraint_design
        if cfg['bounded_fit_profile']!=PROFILE:
            raise ValueError('Unknown bounded fit profile')
        physical=constraint_design(disorder_coeff,[row['label'] for row in selected])
        nvar-=sum(1 for lo,hi in physical['boxes'].values() if lo==hi)
    parameter_budget=budget(a,nvar)
    if not parameter_budget['sufficient']:
        raise ScientificInputError(budget_failure(parameter_budget))
    from . import VERSION
    common=dict(schema_version='xafs-fit-v4',revision=VERSION,absorber=a['absorber'],edge=a['edge'],
        r_window=[a['rmin'],a['rmax']],k_window=[a['kmin'],a['kmax']],kweight=a['kweight'],
        s02_method='uncalibrated_effective_amplitude',s02_assumed=None,s02_fixed=None,
        n_paths_fit=len(selected),window_provenance=windows,
        input_provenance=dict(exafs_path=a['exafs_path'],cif_path=a['cif_path'],
            exafs_sha256=digest(a['exafs_path']),cif_sha256=digest(a['cif_path']),
            fitter_sha256=digest(__file__),backend_sha256=digest(backend.__file__),
            rbkg=a['rbkg'],energy_col=a.get('energy_col',0),mu_col=a.get('mu_col',-1),mu_mode=a.get('mu_mode','direct'),
            i0_col=a.get('i0_col',1),it_col=a.get('it_col',2)),
        scientific_model=cfg,structure=structure,path_selection=selection,scientific_core_version=VERSION,
        fit_inputs=dict(arguments),fit_protocol='scientific-ss' if cfg['paths']=='ss' else 'scientific-ss-ms',
        path_inventory=rows,preprocessing=processing,
        amplitude_provenance=dict(method='effective_amplitude',
            uncertainty_scope='conditional_model_fit_only',total_cn_error=None,
            note='No independent S02 and CN separation. MS amplitudes are not coordination numbers.'))
    if cfg['fit_s02']:
        common.update(s02_assumed=None,s02_fixed=cfg['fit_s02'],s02_method='fixed_for_amplitude_ratio_only')
        common['amplitude_provenance']['note']='CN proxies use amplitude/fixed S02; joint MS occupancy is not modeled.'
    elif cfg.get('audit_role')=='calibration_standard' and cfg.get('standard_cn_fixed') is True:
        common['s02_method']='fixed_CIF_standard_amplitude'
        common['amplitude_provenance']['note']='Fixed standard CIF occupancies and degeneracies; fitted amplitude is candidate S02, conditional on the supplied standard model.'
    from .optimization import INITIALIZATIONS,select_trials,identity
    common['fit_domain']=dict(k_window=common['k_window'],r_window=common['r_window'],
        kweight=common['kweight'],exafs_sha256=common['input_provenance']['exafs_sha256'],
        processed_data_sha256=identity(dict(data_k=np.asarray(data.k,dtype=float).tolist(),
            data_chi=np.asarray(data.chi,dtype=float).tolist())))
    trials=[]
    for index,start in enumerate(INITIALIZATIONS,1):
        trial=dict(trial_id=f'initialization_{index}',initialization_index=index,
            initial_values=list(start),status='started',errors=[])
        trials.append(trial)
        started=time.perf_counter()
        try:
            native=(optimize(data,selected,a,cfg,start,physical=physical) if physical is not None
                    else optimize(data,selected,a,cfg,start))
            trial.update(raw_result=copy.deepcopy(native),
                status='converged' if native.get('fit_ok') is True else 'nonconverged')
        except ScientificInputError:
            # A shared scientific contract failure is not a local optimizer retry.
            raise
        except (RuntimeError,ValueError,ArithmeticError,np.linalg.LinAlgError) as exc:
            trial.update(status='execution_error',qualified=False,
                errors=[dict(stage='optimizer',code=type(exc).__name__,message=str(exc))])
        finally:
            trial['optimizer_seconds']=time.perf_counter()-started
    from .service import prepare_candidate
    return select_trials(trials,common,prepare_candidate)
