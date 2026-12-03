"""LangChain adapters; all numerical work lives in the portable science core."""
import json
from pathlib import Path
from ..science.l1_contract import ContractTool as StructuredTool, FitInput, ListPathsInput, ValidateInput, DESCRIPTIONS
from .artifacts import new_attempt, save_json
from .exafs_validation import remember_fit, validate_cached_fit
from ..science.gate import validate_scientific
from ..science import service

ScientificFitInput = FitInput

def make_scientific_tools(config):
    options = dict(config.scientific_options)
    protocol = config.fit_protocol
    service.options(options, protocol)  # reject invalid settings before calls
    def listing(**arguments):
        try:
            result = service.list_paths(ListPathsInput(**arguments).model_dump(), options, protocol)
        except Exception as exc:
            result = dict(error=f'{type(exc).__name__}: {exc}')
        return json.dumps(result, ensure_ascii=False, allow_nan=False)
    def fitting(**arguments):
        args = FitInput(**arguments).model_dump()
        try:
            result = service.fit(args, options, protocol)
        except Exception as exc:
            result = dict(fit_ok=False, error=f'{type(exc).__name__}: {exc}', error_code='fit_execution_error')
        result.update(new_attempt(args['exafs_path']))
        if result.get('calibration_workflow'):
            from ..science.standard_calibration import archive_evidence
            archive_evidence(result,result['artifact_dir'])
        if result.get('fit_ok'):
            _write_curves(result)
            # Keep the actual FEFF inputs behind path selection after temporary
            # calculation directories disappear. Site labels avoid name clashes.
            import shutil
            for index, row in enumerate(result.get('path_inventory', [])):
                source = Path(row.get('file', ''))
                if source.is_file():
                    target = Path(result['artifact_dir']) / 'feff' / f'{index:04d}_{source.name}'
                    target.parent.mkdir(exist_ok=True)
                    shutil.copy2(source, target)
                    row['archived_file'] = str(target)
        else:
            result.update(record_kind='failed_attempt', fit_inputs=args)
        result['fit_id'] = remember_fit(result)
        result['full_fit_file'] = save_json(result['artifact_dir'], 'fit.json', result)
        from ..science.scientific_fit import digest
        result['full_fit_sha256'] = digest(result['full_fit_file'])
        return json.dumps(service.observation(result), ensure_ascii=False, allow_nan=False)
    def validating(**arguments):
        return validate_cached_fit(**ValidateInput(**arguments).model_dump(),
                                   validator=validate_scientific)
    return [StructuredTool.from_function(listing, name='list_exafs_paths', args_schema=ListPathsInput,
                description=DESCRIPTIONS['list_exafs_paths']),
            StructuredTool.from_function(fitting, name='fit_exafs', args_schema=ScientificFitInput,
                description=DESCRIPTIONS['fit_exafs']),
            StructuredTool.from_function(validating, name='validate_exafs_fit', args_schema=ValidateInput,
                description=DESCRIPTIONS['validate_exafs_fit'])]

def _write_curves(result):
    import numpy as np
    curves = result['curves']
    directory = Path(result['artifact_dir'])
    k = np.asarray(curves['data_k'])
    observed = np.asarray(curves['data_chi'])
    fitted = np.interp(k, curves['model_k'], curves['model_chi'])
    target = directory / 'fit_curves.txt'
    np.savetxt(target, np.column_stack([k, observed, fitted]), header='k chi_data chi_model')
    result['fit_data_file'] = str(target)
    try:
        from matplotlib.figure import Figure
        from matplotlib.backends.backend_agg import FigureCanvasAgg
        fig = Figure(figsize=(8, 4)); FigureCanvasAgg(fig)
        ax = fig.subplots()
        weight = result['kweight']
        ax.plot(k, observed*k**weight, label='data')
        ax.plot(k, fitted*k**weight, label='model')
        ax.set(xlabel='k (1/angstrom)', ylabel=f'k^{weight} chi(k)')
        ax.legend(); fig.tight_layout()
        target = directory / 'fit.png'; fig.savefig(target, dpi=160)
        result['fit_plot'] = str(target)
    except Exception as exc:
        result['artifact_warnings'] = [f'Plot export failed: {type(exc).__name__}']
