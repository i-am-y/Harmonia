"""Opt-in benchmark bounds expressed on actual fitted paths and physical parameters."""
from types import SimpleNamespace

import numpy as np

from .scientific_protocol import ScientificInputError, VERSION as INTERFACE

PROFILE = 's342-bounded-v1'
SIGMA2 = (.003, .020)
ENERGY = (-10., 10.)
S02 = (.60, 1.)
AMP_FLOOR = 1.e-12
ACTIVE_TOL = {'sigma2': 1.e-7, 'delta_E0_eV': 1.e-5, 'true_s02': 1.e-6, 'effective_amplitude': 1.e-9}


def fixed_standard(cfg):
    return cfg.get('audit_role') == 'calibration_standard' and cfg.get('standard_cn_fixed') is True


def _fail(code, message, **details):
    raise ScientificInputError(dict(fit_ok=False, error=message, error_code=code,
        scientific_interface_version=INTERFACE, error_stage='physical_constraint_preflight',
        retryable=True, bounded_fit_profile=PROFILE, **details,
        retry_hints=['Use another allowed disorder model with a feasible variance for every selected path. '
                     'Keep the data-supported windows and physical constraints.']))


def constraint_design(coefficients, labels):
    """Compile precisely the coefficients used in native FEFF expressions."""
    if coefficients is None:
        _fail('physical_constraint_expression_unsupported',
              'This bounded profile requires the affine disorder expressions of the released catalog')
    coeff = [{n: float(f'{v:.14g}') for n, v in row.items() if v != 0.} for row in coefficients]
    names = sorted({n for row in coeff for n in row})
    matrix = np.array([[row.get(n, 0.) for n in names] for row in coeff], dtype=float)
    boxes = {n: [0., np.inf] for n in names}
    coupled = []
    for i, row in enumerate(coeff):
        if not row or max(row.values()) <= 0:
            _fail('physical_constraint_infeasible', 'Selected path cannot reach positive variance with nonnegative parameters',
                  path_label=labels[i], expression=row, required_path_sigma2=list(SIGMA2))
        if len(row) != 1:
            coupled.append(i)
            continue
        name, weight = next(iter(row.items()))
        lo, hi = (limit / weight for limit in SIGMA2)
        if lo * weight < SIGMA2[0]:
            lo = np.nextafter(lo, np.inf)
        if hi * weight > SIGMA2[1]:
            hi = np.nextafter(hi, -np.inf)
        boxes[name][0] = max(boxes[name][0], lo)
        boxes[name][1] = min(boxes[name][1], hi)
    for name, (lo, hi) in boxes.items():
        if lo > hi:
            _fail('physical_constraint_infeasible', 'Shared disorder parameter has an empty feasible interval',
                  parameter=name, intersection=[lo, hi], path_labels=list(labels),
                  path_coefficient_matrix=matrix.tolist(), coefficient_names=names,
                  required_path_sigma2=list(SIGMA2))
        if lo == hi:
            # A roundoff-sized intersection is handled as a fixed value in native Larch.
            boxes[name] = [lo, lo]
    design = dict(coefficients=coeff, names=names, matrix=matrix, boxes=boxes, coupled=coupled)
    if coupled:
        from scipy.optimize import linprog
        a = matrix[coupled]
        # The extra variable is common interior slack. Bounds themselves remain physical.
        lim = np.array([SIGMA2[1], -SIGMA2[0]])
        lp = linprog(np.r_[np.zeros(len(names)), -1.],
            A_ub=np.c_[np.vstack([a, -a]), np.ones(2*len(a))], b_ub=np.repeat(lim, len(a)),
            bounds=[tuple(boxes[n]) for n in names]+[(0., (SIGMA2[1]-SIGMA2[0])/2)],
            method='highs')
        if not lp.success:
            _fail('physical_constraint_infeasible' if lp.status == 2 else 'physical_constraint_feasibility_error',
                  'Could not establish feasibility for coupled path variances',
                  feasibility_status=int(lp.status), solver_message=str(lp.message), path_labels=list(labels),
                  path_coefficient_matrix=matrix.tolist(), coefficient_names=names,
                  required_path_sigma2=list(SIGMA2))
        design['center'] = lp.x[:-1]
        design['slack'] = float(lp.x[-1])
    return design


def initial_parameters(cfg, design, start, initial_disorder, distance_names):
    from larch.fitting import guess, param, param_group

    amp_bounds = S02 if fixed_standard(cfg) else (AMP_FLOOR, np.inf)
    pars = param_group(amp=guess(float(np.clip(start[0], *amp_bounds)), min=amp_bounds[0], max=amp_bounds[1]),
                       del_e0=guess(float(np.clip(start[1], *ENERGY)), min=ENERGY[0], max=ENERGY[1]))
    for name in distance_names:
        setattr(pars, name, guess(start[2]))
    for name, (lo, hi) in design['boxes'].items():
        # Only the requested initialization is mapped to feasibility. Fitted values are never altered.
        if lo == hi:
            setattr(pars, name, param(value=float(lo), vary=False))
            continue
        margin = min(1.e-5, (hi-lo)*.05)
        value = float(np.clip(initial_disorder, lo+margin, hi-margin))
        setattr(pars, name, guess(value, min=lo, max=hi))
    return pars


class _BudgetReached(RuntimeError):
    pass


def coupled_feffit(pars, dataset, design, max_evaluations):
    """Fit the native complex Larch residual with linear path constraints in SciPy."""
    from lmfit import Parameters
    from larch.xafs.feffdat import FEFFDAT_VALUES
    from larch.xafs.sigma2_models import add_sigma2funcs
    from scipy.optimize import Bounds, LinearConstraint, minimize

    params = Parameters()
    add_sigma2funcs(params)
    params._asteval.symtable.update({key: 1. for key in FEFFDAT_VALUES})
    for name, p in pars._params.items():
        params.add(name, value=p.value, vary=p.vary, min=p.min, max=p.max)
    dataset.prepare_fit(params)
    names = [n for n in pars._params if params[n].vary]
    x0 = np.array([params[n].value for n in names])
    scale = np.array([.8 if n == 'amp' else 5. if n == 'del_e0' else .006 if n in design['names'] else .03
                      for n in names])
    bounds = Bounds([params[n].min/s for n,s in zip(names,scale)],
                    [params[n].max/s for n,s in zip(names,scale)])
    a = design['matrix'][design['coupled']]
    varying = {n: a[:, i] for i,n in enumerate(design['names']) if params[n].vary}
    fixed = sum((a[:, i]*params[n].value for i,n in enumerate(design['names']) if not params[n].vary),
                np.zeros(a.shape[0]))
    matrix = np.stack([varying.get(n, np.zeros(a.shape[0])) for n in names], axis=1)*scale
    guard = min(1.e-10, design['slack']*.25)
    lo, hi = SIGMA2[0]+guard-fixed, SIGMA2[1]-guard-fixed
    start = x0/scale
    if np.any(matrix@start < lo) or np.any(matrix@start > hi):
        center = dict(zip(design['names'], design['center']))
        anchor = np.array([center.get(n, x)/s for n,x,s in zip(names,x0,scale)])
        mv = matrix@anchor
        dv = matrix@(start-anchor)
        fraction = min([1.] + [(h-m)/d if d>0 else (l-m)/d
                               for l,h,m,d in zip(lo,hi,mv,dv) if d != 0])
        start = anchor + np.clip(fraction*.9, 0., 1.)*(start-anchor)
    actual_start = dict(zip(names, (start*scale).tolist()))

    def residual(x, data_only=False):
        for name, value in zip(names, x*scale):
            params[name].value = value
        return dataset._residual(params, data_only=data_only)

    data = residual(start, data_only=True)
    normalizer = float(data@data)
    if not np.isfinite(normalizer) or normalizer <= 0:
        raise ValueError('Native residual has no finite signal support')
    calls = 0
    last = start.copy()

    def objective(x):
        nonlocal calls
        if calls >= max_evaluations:
            raise _BudgetReached
        calls += 1
        r = residual(x)
        return float(r@r/normalizer)

    def iteration(x):
        nonlocal last
        if np.all(matrix@x >= lo-1.e-12) and np.all(matrix@x <= hi+1.e-12):
            last = np.array(x, copy=True)

    try:
        opt = minimize(objective, start, method='SLSQP', bounds=bounds,
                       constraints=[LinearConstraint(matrix, lo, hi)], callback=iteration,
                       options=dict(maxiter=max_evaluations, ftol=1.e-12, eps=1.e-6))
    except _BudgetReached:
        opt = SimpleNamespace(x=last, success=False, status=-1, nit=None, njev=None,
                              message='Native residual evaluation budget exhausted; last feasible iteration retained')
    best = opt.x
    best_resid = residual(best)
    sse = float(best_resid@best_resid)
    ni, nv = float(dataset.n_idp), len(names)
    scaled_covariance = None
    covariance_evaluations = 0
    if opt.success:
        # Local conditional errors use the Jacobian of the same native residual. One-sided
        # differences preserve a parameter box at active limits. Path constraints are
        # not a probability model and do not yield symmetric boundary confidence limits.
        cols = []
        for i in range(nv):
            point = best.copy()
            step = 1.e-5 if best[i]+1.e-5 <= bounds.ub[i] else -1.e-5
            point[i] = np.clip(best[i]+step, bounds.lb[i], bounds.ub[i])
            width = point[i]-best[i]
            if width == 0:
                break
            cols.append((residual(point)-best_resid)/width/scale[i])
            covariance_evaluations += 1
        if len(cols)==nv:
            jac = np.array(cols).T
            if np.isfinite(jac).all() and np.linalg.matrix_rank(jac)==nv:
                normal_inv = np.linalg.pinv(jac)
                var_scale = sse/(ni-nv)
                cov = (normal_inv@normal_inv.T)*var_scale
                if np.isfinite(cov).all() and (cov.diagonal()>0).all():
                    scaled_covariance = cov
                    for name, se in zip(names, np.sqrt(cov.diagonal())):
                        params[name].stderr = float(se)
    residual(best)
    dataset.save_outputs()
    details = SimpleNamespace(scaled_covar=scaled_covariance, var_names=names, status=int(opt.status),
                              nit=opt.nit, njev=opt.njev, covariance_evaluations=covariance_evaluations,
                              initial_parameters=actual_start, raw_final_parameters=dict(zip(names,(best*scale).tolist())))
    return SimpleNamespace(params=params, var_names=names, fit_details=details, success=bool(opt.success),
        nfev=calls, n_independent=ni, nvarys=nv, chi2_reduced=sse*ni/(len(best_resid)*(ni-nv)),
        rfactor=sse/normalizer, errorbars=scaled_covariance is not None, message=str(opt.message))


def constraint_record(cfg, design, result, rows, initial_values):
    role = 'true_s02' if fixed_standard(cfg) else 'effective_amplitude'
    fits = result.params
    values = {name: float(fits[name].value) for name in result.var_names}
    specs = [('delta_E0_eV', values['del_e0'], ENERGY), (role, values['amp'], S02 if role=='true_s02' else (0., None))]
    bounds = []
    entries = [(q,v,edges,None) for q,v,edges in specs]
    entries.extend(('sigma2', row['sigma2'], SIGMA2, row['path_label']) for row in rows)
    for quantity, value, (lo, hi), label in entries:
        tol = ACTIVE_TOL[quantity]
        sides = [side for side, edge in [('lower', lo), ('upper', hi)]
                 if edge is not None and abs(value-edge)<=tol]
        ok = value >= lo if quantity!='effective_amplitude' else value>0
        ok = bool(ok and (hi is None or value<=hi))
        bounds.append(dict(quantity=quantity, value=value, limits=[lo, hi], active_sides=sides,
            feasible=ok, path_label=label,
            numerical_roundoff_only=not ok and quantity=='sigma2' and lo-1.e-12<=value<=hi+1.e-12))
    info = result.fit_details
    applied = getattr(info, 'initial_parameters', initial_values)
    native_final = getattr(info, 'raw_final_parameters', values)
    return dict(profile=PROFILE, solver='Larch residual / SciPy SLSQP' if design['coupled'] else 'Larch feffit / lmfit leastsq',
        amplitude_role=role, amplitude_numerical_lower_floor=AMP_FLOOR if role=='effective_amplitude' else None,
        feasible=all(x['feasible'] or x['numerical_roundoff_only'] for x in bounds),
        checks=bounds, active=[x for x in bounds if x['active_sides']], physical_sigma2=list(SIGMA2),
        disorder_parameters={n: float(fits[n].value) for n in design['names']},
        fixed_disorder_parameters={n: float(fits[n].value) for n in design['names'] if not fits[n].vary},
        disorder_coefficient_names=design['names'], disorder_matrix=design['matrix'].tolist(),
        disorder_boxes={n:[float(lo), None if np.isinf(hi) else float(hi)] for n,(lo,hi) in design['boxes'].items()},
        coupled_path_indices=design['coupled'], feasibility_slack=design.get('slack'),
        initial_parameters=applied, raw_final_parameters=native_final,
        raw_solver_success=bool(result.success), raw_solver_message=str(result.message),
        raw_solver_nfev=int(result.nfev), raw_solver_status=getattr(info, 'status', getattr(info, 'ier', None)),
        raw_solver_iterations=getattr(info, 'nit', None), raw_solver_errorbars=bool(result.errorbars),
        covariance_evaluations=getattr(info, 'covariance_evaluations', None),
        uncertainty_scope='Local conditional covariance. Active physical limits require review before symmetric interval use.')
