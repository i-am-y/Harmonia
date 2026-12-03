"""Cross-field checks on canonical fit records, independent of material priors."""
import ast
import math
from .integrity import finite,cn_unavailable
from .covariance import validate_covariance

VERSION = 'fit-numeric-contract-1.1-explicit-CN-denominator'


def expression_value(expression, params):
    """Evaluate the bounded arithmetic subset used by linear path models."""
    def walk(node):
        if isinstance(node, ast.Constant) and finite(node.value): return float(node.value)
        if isinstance(node, ast.Name) and node.id in params and finite(params[node.id]): return params[node.id]
        if isinstance(node, ast.UnaryOp) and isinstance(node.op, (ast.UAdd, ast.USub)):
            value = walk(node.operand)
            return -value if isinstance(node.op, ast.USub) else value
        if isinstance(node, ast.BinOp):
            a, b = walk(node.left), walk(node.right)
            if isinstance(node.op, ast.Add): return a + b
            if isinstance(node.op, ast.Sub): return a - b
            if isinstance(node.op, ast.Mult): return a * b
            if isinstance(node.op, ast.Div): return a / b
        raise ValueError('unsupported arithmetic expression')
    if finite(expression): return expression
    if not isinstance(expression, str) or len(expression) > 2000: raise ValueError('invalid expression')
    tree = ast.parse(expression, mode='eval')
    if sum(1 for _ in ast.walk(tree)) > 200: raise ValueError('expression too large')
    value = walk(tree.body)
    if not finite(value): raise ValueError('expression is nonfinite')
    return value


def numeric_issues(fit):
    issues = []
    def add(code, path, message):
        issues.append(dict(code=code, path=path, message=message, stage='input_integrity'))
    def match(a, b, path, code='numeric_identity_mismatch'):
        if finite(a) and finite(b) and not math.isclose(a, b, rel_tol=1e-8, abs_tol=1e-10):
            add(code, path, f'{path}: exported value {a!r} differs from recomputed {b!r}')
    strict = fit.get('schema_version') == 'xafs-fit-v4'
    params = fit.get('params')
    if params is None and not strict: params = {}
    if not isinstance(params, dict) or (strict and not params):
        add('parameter_mapping_invalid', 'params', 'Canonical v4 params must declare the floated parameter mapping')
        params = {}
    for n, value in params.items():
        if not isinstance(n, str) or not n or not finite(value):
            add('parameter_invalid', 'params.' + str(n), 'Fitted parameters require finite numeric values and names')
        elif (n=='ss' or n.startswith(('u_','ss_'))) and value<0:
            add('negative_disorder_parameter','params.'+n,'Atomic/path variance parameters cannot be negative')
        elif n=='theta' and value<=0: add('Debye_temperature_invalid','params.theta','Debye temperature must be positive')
    if strict:
        for name in ['amp','del_e0']:
            if name not in params: add('fitted_parameter_missing', 'params.'+name, 'Canonical scientific model requires the floated '+name+' parameter')
        if not any(n=='dr' or n.startswith('dr_') for n in params if isinstance(n,str)):
            add('fitted_distance_parameter_missing','params','Canonical scientific model requires a distance parameter')
        if not any(n=='ss' or n=='theta' or n.startswith(('u_','ss_')) for n in params if isinstance(n,str)):
            add('fitted_disorder_parameter_missing','params','Canonical scientific model requires a disorder parameter')
    stats = fit.get('fit_statistics') or {}
    match(fit.get('rf_recomputed'),stats.get('r_factor'),'rf_recomputed')
    if params:
        match(stats.get('n_variables'), len(params), 'fit_statistics.n_variables', 'parameter_count_mismatch')
    for top, name in [('amplitude_S02', 'amp'), ('effective_amplitude', 'amp'), ('delta_E0_eV', 'del_e0')]:
        if name in params: match(fit.get(top), params[name], top)
    errors = fit.get('parameter_errors')
    if errors is not None and not isinstance(errors, dict):
        add('parameter_errors_invalid', 'parameter_errors', 'Parameter errors must be a mapping or absent')
    elif isinstance(errors, dict):
        for n, se in errors.items():
            if n not in params and params: add('error_parameter_unknown', 'parameter_errors.' + n, 'Error refers to an undeclared floated parameter')
            if se is not None and (not finite(se) or se < 0):
                add('standard_error_invalid', 'parameter_errors.' + n, 'Standard error must be finite and nonnegative or null')
        match(fit.get('amplitude_err'), errors.get('amp'), 'amplitude_err')
    cov = validate_covariance(fit.get('parameter_covariance'), errors, list(params) if params else None)
    if cov['status'] == 'invalid':
        for reason in cov['reasons']: add(reason.split(':')[0], 'parameter_covariance', reason)
    windows = [fit.get('k_window'), fit.get('r_window')]
    if all(isinstance(w, (list, tuple)) and len(w) == 2 and all(finite(v) for v in w) and w[0] < w[1] for w in windows):
        k, r = windows
        nind = 1 + 2 * (k[1] - k[0]) * (r[1] - r[0]) / math.pi
        actual = len(params) if params else stats.get('n_variables')
        if finite(actual) and nind <= actual:
            add('insufficient_information', 'parameter_budget', f'Need N_ind > actual floated parameter count; {nind:.12g} <= {actual}')
        budget = fit.get('parameter_budget')
        if budget is not None:
            if not isinstance(budget, dict): add('budget_invalid', 'parameter_budget', 'Budget must be an object')
            else:
                match(budget.get('n_independent'), nind, 'parameter_budget.n_independent')
                match(budget.get('n_variables'), actual, 'parameter_budget.n_variables', 'parameter_count_mismatch')
                for field, expected in [('effective_k_window', k), ('r_window', r)]:
                    supplied = budget.get(field)
                    if supplied is not None and supplied != list(expected):
                        add('budget_window_mismatch', 'parameter_budget.' + field, 'Budget windows differ from fitted windows')
                if 'sufficient' in budget and budget['sufficient'] is not (nind > actual):
                    add('budget_sufficiency_mismatch', 'parameter_budget.sufficient', 'Declared budget sufficiency is inconsistent')
    cfg = fit.get('scientific_model') or {}
    if not isinstance(cfg, dict):
        add('scientific_model_invalid', 'scientific_model', 'Model must be an object'); cfg = {}
    else:
        from .audit_profiles import resolve_profile
        try: resolve_profile(fit)
        except ValueError as exc: add('audit_profile_invalid', 'scientific_model.audit_profile', str(exc))
    if cfg.get('temperature') is not None and (not finite(cfg['temperature']) or cfg['temperature']<0):
        add('model_temperature_invalid', 'scientific_model.temperature', 'Configured temperature must be finite and nonnegative')
    for field in ['s02_fixed','s02_assumed']:
        if fit.get(field) is not None and (not finite(fit[field]) or fit[field]<=0):
            add('amplitude_denominator_invalid',field,'Applied S02 denominator must be positive and finite')
    if fit.get('s02_method')=='uncalibrated_effective_amplitude' and not cn_unavailable(fit):
        add('uncalibrated_denominator_conflict','s02_method','Uncalibrated method cannot carry an assumed/fixed denominator or calibration record')
    if fit.get('s02_method')=='fixed_CIF_standard_amplitude' and (
            cfg.get('audit_role')!='calibration_standard' or cfg.get('standard_cn_fixed') is not True or
            any(fit.get(k) is not None for k in ('s02_fixed','s02_assumed')) or
            any(cfg.get(k) is not None for k in ('fit_s02','calibration_record','conditional_calibration_record'))):
        add('standard_amplitude_semantics_invalid','s02_method','Fixed-CIF standard amplitude requires the standard role and no transferred/assumed denominator')
    structure=fit.get('structure')
    if structure is not None and not isinstance(structure,dict):
        add('structure_invalid','structure','Structure metadata must be an object')
    elif isinstance(structure,dict) and 'sites' in structure:
        sites=structure['sites']
        if not isinstance(sites,list) or any(not isinstance(s,dict) for s in sites):
            add('structure_sites_invalid','structure.sites','Sites must be a list of objects')
        elif sites:
            weights=[s.get('weight') for s in sites]
            ids=[s.get('site_index') for s in sites]
            if any(not isinstance(s,int) or isinstance(s,bool) or s<=0 for s in ids) or any(not finite(w) or not 0<w<=1 for w in weights) or not math.isclose(sum(w for w in weights if finite(w)),1.,rel_tol=1e-8,abs_tol=1e-10) or len(set(ids))!=len(ids):
                add('structure_site_weights_invalid','structure.sites','Unique fixed site weights must be positive and sum to one')
    tolerance = cfg.get('omitted_norm_tolerance', .01)
    if not finite(tolerance) or tolerance < 0:
        add('tail_tolerance_invalid', 'scientific_model.omitted_norm_tolerance', 'Tail tolerance must be finite and nonnegative')
    tail = fit.get('fitted_path_tail')
    if tail is not None and (not isinstance(tail, dict) or (tail.get('status') == 'checked' and
            (not finite(tail.get('omitted_complex_norm_over_data')) or tail['omitted_complex_norm_over_data'] < 0))):
        add('path_tail_invalid', 'fitted_path_tail', 'Checked path contribution must be finite and nonnegative')
    for container, multiple in [('shells', False), ('multiple_scattering_paths', True)]:
        rows = fit.get(container, [])
        if not isinstance(rows, list):
            add('paths_not_list', container, 'Paths must be a list'); continue
        for i, row in enumerate(rows):
            prefix = f'{container}.{i}'
            if not isinstance(row, dict): add('path_not_object', prefix, 'Path must be an object'); continue
            for field in ['R_eff_crystal', 'bond_length_fit', 'delta_R', 'sigma2', 'crystal_degeneracy']:
                if not finite(row.get(field)): add('path_number_missing', prefix + '.' + field, 'Required path number is missing or nonfinite')
            for field in ['R_eff_crystal', 'bond_length_fit', 'crystal_degeneracy']:
                if finite(row.get(field)) and row[field] <= 0: add('path_number_nonpositive', prefix + '.' + field, 'Path lengths and degeneracies must be positive')
            if finite(row.get('sigma2')) and row['sigma2'] < 0: add('negative_disorder', prefix + '.sigma2', 'Path variance must be nonnegative')
            if finite(row.get('R_eff_crystal')) and finite(row.get('delta_R')):
                match(row.get('bond_length_fit'), row['R_eff_crystal'] + row['delta_R'], prefix + '.bond_length_fit')
            if multiple:
                nleg = row.get('nleg')
                if isinstance(nleg, bool) or not isinstance(nleg, int) or nleg < 3:
                    add('MS_leg_count_invalid', prefix + '.nleg', 'MS needs an integer leg count >= 3')
                if row.get('coordination_number') is not None or row.get('coordination_number_err') is not None:
                    add('MS_CN_forbidden', prefix + '.coordination_number', 'MS does not define a coordination number')
                if row.get('scattering_type','multiple')!='multiple': add('MS_type_invalid',prefix+'.scattering_type','MS must be labelled multiple scattering')
                if 'effective_path_length_fit' in row: match(row['effective_path_length_fit'],row.get('bond_length_fit'),prefix+'.effective_path_length_fit')
            elif row.get('nleg', 2) != 2 or row.get('scattering_type', 'single') != 'single':
                add('SS_type_invalid', prefix, 'Single-scattering shell must have two legs')
            for field, value in row.items():
                if (field.endswith('_err') or field.endswith('_err_conditional') or field.endswith('_err_calibration')) and value is not None and (not finite(value) or value < 0):
                    add('standard_error_invalid', prefix + '.' + field, 'Path standard error must be nonnegative or null')
            weight = row.get('site_weight', 1.)
            if not finite(weight) or not 0 < weight <= 1:
                add('site_weight_invalid', prefix + '.site_weight', 'Fixed site weight must be in (0,1]')
            if isinstance(structure,dict) and isinstance(structure.get('sites'),list) and 'site_index' in row:
                hits=[s for s in structure['sites'] if isinstance(s,dict) and s.get('site_index')==row['site_index']]
                if len(hits)!=1: add('path_site_mismatch',prefix+'.site_index','Path must bind to a unique declared absorber site')
                elif 'site_weight' in row: match(weight,hits[0].get('weight'),prefix+'.site_weight','path_site_weight_mismatch')
            if finite(row.get('unweighted_path_degeneracy')) and finite(weight):
                match(row.get('crystal_degeneracy'), row['unweighted_path_degeneracy'] * weight, prefix + '.crystal_degeneracy')
            expressions = row.get('parameter_expressions') or {}
            if not isinstance(expressions, dict): add('expressions_invalid', prefix + '.parameter_expressions', 'Expressions must be a mapping'); expressions = {}
            for field, target in [('deltar', 'delta_R'), ('sigma2', 'sigma2')]:
                if field not in expressions: continue
                expr = expressions[field]
                if cfg.get('disorder') == 'debye' and field == 'sigma2': continue  # nonlinear Larch Debye function; separate scientific check
                try: value = expression_value(expr, params)
                except (ValueError, TypeError, SyntaxError, ZeroDivisionError, OverflowError, RecursionError):
                    add('expression_invalid', prefix + '.parameter_expressions.' + field, 'Unsupported or unresolved path expression'); continue
                match(row.get(target), value, prefix + '.' + target, 'path_expression_mismatch')
            if 's02' in expressions and finite(params.get('amp')) and finite(weight):
                try: match(expression_value(expressions['s02'], params), params['amp'] * weight, prefix + '.parameter_expressions.s02')
                except (ValueError, TypeError, SyntaxError, ZeroDivisionError, OverflowError, RecursionError):
                    add('expression_invalid', prefix + '.parameter_expressions.s02', 'Invalid amplitude expression')
            denominator = next((v for v in [fit.get('s02_fixed'),fit.get('s02_assumed'),cfg.get('fit_s02')] if v is not None),None)
            # Historical explicitly assumed records retain their original
            # numeric contract. New fits never infer a denominator here.
            if denominator is None and fit.get('s02_method')=='assumed_0.9':denominator=.9
            fixed_standard=(cfg.get('audit_role')=='calibration_standard' and cfg.get('standard_cn_fixed') is True and
                fit.get('s02_method')=='fixed_CIF_standard_amplitude')
            if not multiple and fixed_standard:
                if row.get('cn_provenance')!='fixed_standard_CIF':
                    add('standard_CN_provenance_invalid',prefix+'.cn_provenance','Fixed standard CN must be labelled a CIF input assumption')
                match(row.get('coordination_number'),row.get('crystal_degeneracy'),prefix+'.coordination_number')
            elif not multiple and cn_unavailable(fit):
                if row.get('coordination_number') is not None or row.get('cn_provenance')!='uncalibrated_amplitude':
                    add('uncalibrated_CN_forbidden',prefix+'.coordination_number','No eligible denominator: CN must be explicitly unavailable')
                if any(row.get(k) is not None for k in ('coordination_number_err','coordination_number_err_conditional','coordination_number_err_calibration')):
                    add('uncalibrated_CN_uncertainty_forbidden',prefix+'.coordination_number_err','Unavailable CN cannot carry an invented error bar')
            elif not multiple and finite(denominator) and denominator > 0 and finite(params.get('amp')) and finite(row.get('crystal_degeneracy')):
                match(row.get('coordination_number'), row['crystal_degeneracy'] * params['amp'] / denominator, prefix + '.coordination_number')
            geometry = row.get('geometry')
            if geometry is None and multiple:
                add('MS_geometry_missing', prefix + '.geometry', 'MS requires the FEFF path geometry')
            elif geometry is not None:
                try:
                    if not isinstance(geometry, list) or len(geometry) != row.get('nleg', 2): raise ValueError()
                    xyz = []
                    for atom in geometry:
                        if not isinstance(atom, (list, tuple)) or len(atom) < 4: raise ValueError()
                        # FEFF's canonical geometry exports fixed-width coordinate
                        # strings. Parse only these coordinates, retaining source.
                        coordinates = [float(x) for x in atom[-3:] if not isinstance(x, bool)]
                        if len(coordinates) != 3 or not all(finite(x) for x in coordinates): raise ValueError()
                        xyz.append(coordinates)
                    lengths = [math.dist(xyz[j], xyz[(j+1) % len(xyz)]) for j in range(len(xyz))]
                    if any(x <= 0 for x in lengths): raise ValueError()
                    if finite(row.get('R_eff_crystal')) and not math.isclose(sum(lengths)/2, row['R_eff_crystal'], rel_tol=1e-4, abs_tol=1e-3): raise ValueError()
                except (TypeError, ValueError, IndexError, OverflowError):
                    add('path_geometry_invalid', prefix + '.geometry', 'Geometry must have nleg finite vertices, nonzero legs and consistent half-perimeter (FEFF rounding tolerance 0.001 A)')
    return issues
