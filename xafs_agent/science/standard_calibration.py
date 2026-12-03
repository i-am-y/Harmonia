"""Bounded host foil calibration with immutable, identity-verified receipts.

Recipes are paired by hashes or explicitly supplied by the host. No LLM,
sample-name lookup, target coordination value, or sample-driven foil tuning.
The fixed-CIF standard amplitude is provisional; review gates stay unchanged.
"""
import copy
import importlib.metadata
import json
from pathlib import Path
from uuid import uuid4

from .calibration import digest, _sha, validate_candidate
from .integrity import finite
from .scientific_protocol import ScientificInputError,VERSION as INTERFACE_VERSION
from ..operations.common import atomic_json, file_lock, fingerprint

VERSION='xafs-host-standard-calibration-v1'
MODEL_KEYS=('sites','disorder','distance_model','candidate_rmax','max_ms_legs',
    'threshold','omitted_norm_tolerance','reference_sigma2','temperature')
TRANSFER_KEYS=MODEL_KEYS+('edge_step_scale','e0','pre1','pre2','norm1','norm2','norm_order')
FIT_KEYS={'kmin','kmax','rmin','rmax','kweight','rbkg','energy_col','mu_col','mu_mode','i0_col','it_col'}
STANDARD_OPTIONS={'data_kind','energy_unit','axis_policy','edge_step_scale','e0','pre1','pre2','norm1','norm2','norm_order'}
ROOT=Path(__file__).resolve().parents[2]


def validate_recipe(recipe,explicit=False):
    if not isinstance(recipe,dict):
        raise ValueError('Host standard recipe must be an object')
    for key in ('id','absorber','edge','reference_exafs_path','reference_cif_path'):
        if not isinstance(recipe.get(key),str) or not recipe[key].strip():
            raise ValueError('Missing host standard recipe '+key)
    for key in ('reference_exafs_sha256','reference_cif_sha256'):
        if not _sha(recipe.get(key)):
            raise ValueError('Host standard recipe requires hashed inputs: '+key)
    if recipe.get('standard_cn_fixed') is not True or any(recipe.get(k) is not False for k in
            ('standard_cn_confirmed','transferability_confirmed')):
        raise ValueError('Host foil recipe needs fixed CIF CN and unconfirmed review flags')
    families=recipe.get('compatible_families')
    if not isinstance(families,dict) or set(families)!= {'sites','disorder','distance_model'} or any(
            not isinstance(v,list) or not v or any(not isinstance(s,str) for s in v) for v in families.values()):
        raise ValueError('Declare supported standard model families')
    if not recipe.get('protocols') or any(p not in ('scientific-ss','scientific-ss-ms') for p in recipe['protocols']):
        raise ValueError('Declare supported standard protocols')
    args=recipe.get('fit_arguments')
    if not isinstance(args,dict) or set(args)-FIT_KEYS or not {'kmin','kmax','rmin','rmax','kweight','rbkg'}<=set(args):
        raise ValueError('Declare fixed standard fit arguments; sample/model arguments are forbidden')
    from .scientific_protocol import budget
    budget(args,4)
    if any(not finite(args[k]) for k in ('kmin','kmax','rmin','rmax','rbkg')) or args['rbkg']<=0 or type(args['kweight']) is not int or args['kweight'] not in (1,2,3):
        raise ValueError('Invalid fixed foil fit arguments')
    opts=recipe.get('standard_options',{})
    if not isinstance(opts,dict) or set(opts)-STANDARD_OPTIONS:
        raise ValueError('Unsupported standard preprocessing overrides')
    scope=recipe.get('sample_scope')
    if scope is None and explicit:
        return recipe
    if not isinstance(scope,list) or not scope or any(not isinstance(s,dict) or
            not _sha(s.get('exafs_sha256')) or not _sha(s.get('cif_sha256')) for s in scope):
        raise ValueError('Host recipe requires explicit paired sample identities')
    return recipe


def _input_path(value):
    path=Path(value).expanduser()
    return path.resolve() if path.is_absolute() else (ROOT/path).resolve()


def runtime_identity():
    from .feff_generation import binaries
    sources={p.name:digest(p) for p in sorted(Path(__file__).parent.glob('*.py'))}
    return dict(source_sha256=sources,
        packages={name:importlib.metadata.version(name) for name in ('xraylarch','numpy','scipy','pymatgen','spglib')},
        feff_binaries={engine:binaries(engine) for engine in ('feff8l','feff6l')})


def _fail(message,code='standard_calibration_unavailable',**details):
    raise ScientificInputError(dict(error=message,error_code=code,fit_ok=False,
        stage='standard_calibration',retryable=False,assumed_denominator=None,scientific_interface_version=INTERFACE_VERSION,
        retry_hints=['Host must review the paired foil/recipe and retained standard result; do not tune S02 or retry sample windows to fix a standard failure.'],**details))


def _read_verified(entry,path_field,sha_field):
    path=Path(entry[path_field])
    if not path.is_file() or digest(path)!=entry[sha_field]:
        _fail('Standard calibration artifact identity mismatch',code='calibration_artifact_integrity',artifact=str(path))
    return json.loads(path.read_text(encoding='utf8'))


def archive_evidence(result,directory):
    """Put the exact foil fit and audit beside its sample for portable export."""
    workflow=result.get('calibration_workflow')
    if not workflow:return
    import shutil
    target=Path(directory)/'calibration_standard'
    target.mkdir(parents=True,exist_ok=False)
    for path_key,sha_key,name in [('standard_fit_file','standard_fit_sha256','fit.json'),
            ('standard_validation_file','standard_validation_sha256','validation.json')]:
        _read_verified(workflow,path_key,sha_key)
        destination=target/name
        shutil.copy2(workflow[path_key],destination)
        if digest(destination)!=workflow[sha_key]:
            _fail('Archived foil copy differs from its receipt',code='calibration_artifact_integrity')
        workflow['archived_'+path_key]=str(destination)
    # Original source paths remain intact in the fit. The archive mapping is
    # separate, so export does not rewrite the scientific input provenance.
    foil=json.loads((target/'fit.json').read_text(encoding='utf8'))
    copies=archive_native_paths(foil,target)
    atomic_json(target/'archive_mapping.json',dict(standard_fit_sha256=workflow['standard_fit_sha256'],
        standard_validation_sha256=workflow['standard_validation_sha256'],feff_files=copies))
    result['calibration_selection']['workflow']=copy.deepcopy(workflow)


def archive_native_paths(foil,directory):
    """Retain native FEFF bytes while keeping original generation paths intact."""
    import shutil
    copies={}
    def store(original,destination,expected):
        if not original.is_file() or digest(original)!=expected:
            _fail('Standard FEFF artifact missing or differs from its native hash',
                code='calibration_artifact_integrity',artifact=str(original))
        destination.parent.mkdir(parents=True,exist_ok=True)
        if not destination.exists():shutil.copy2(original,destination)
        if digest(destination)!=expected:
            _fail('Standard FEFF archive identity mismatch',code='calibration_artifact_integrity',artifact=str(destination))
        copies[str(original)]=dict(path=str(destination),sha256=expected)
    for row in foil.get('path_inventory',[]):
        original=Path(row.get('archived_file') or row['file'])
        destination=Path(directory)/'feff'/('site'+str(row['site_index']))/original.name
        store(original,destination,row['path_sha256'])
        row['archived_file']=str(destination)
    for receipt in (foil.get('structure') or {}).get('feff_generations',[]):
        for attempt in receipt.get('attempts',[]):
            original=Path(attempt.get('archived_input_path') or attempt['input_path'])
            destination=Path(directory)/'feff'/('site'+str(receipt['site_index']))/attempt['engine']/'feff.inp'
            store(original,destination,attempt['input_sha256'])
            attempt['archived_input_path']=str(destination)
    provenance=foil.get('input_provenance') or {}
    for key,name,sha_key in [('exafs_path','spectrum.dat','exafs_sha256'),('cif_path','structure.cif','cif_sha256')]:
        if provenance.get(key):
            store(Path(provenance[key]),Path(directory)/'inputs'/name,provenance[sha_key])
    return copies


def calibrate(arguments,config,protocol,selection,*,standard_fit):
    cfg=copy.deepcopy(config);decision=copy.deepcopy(selection)
    recipe=validate_recipe(decision.pop('standard_recipe'),explicit=decision.get('source')=='explicit_host_recipe')
    if protocol not in recipe['protocols'] or any(cfg.get(k) not in v for k,v in recipe['compatible_families'].items()):
        _fail('Paired foil recipe does not support this protocol or model family',
            recipe_id=recipe['id'],sample_model={k:cfg.get(k) for k in MODEL_KEYS})
    if recipe['absorber']!=arguments.get('absorber') or recipe['edge']!=arguments.get('edge','K'):
        _fail('Paired foil absorber/edge mismatch',recipe_id=recipe['id'])
    specimen=digest(_input_path(arguments['exafs_path']));structure=digest(_input_path(arguments['cif_path']))
    scope=recipe.get('sample_scope') or [dict(exafs_sha256=specimen,cif_sha256=structure)]
    if not any(s['exafs_sha256']==specimen and s['cif_sha256']==structure for s in scope):
        _fail('Sample spectrum/CIF is outside the host foil pairing',recipe_id=recipe['id'])
    for field,sha_field in [('reference_exafs_path','reference_exafs_sha256'),('reference_cif_path','reference_cif_sha256')]:
        path=_input_path(recipe[field])
        if not path.is_file() or digest(path)!=recipe[sha_field]:
            _fail('Paired foil input missing or SHA256 changed',code='calibration_input_identity',recipe_id=recipe['id'],input=str(path))
    if specimen==recipe['reference_exafs_sha256']:
        _fail('Self-calibration cannot validate a foil',code='self_calibration')
    # Copy numerical path/parameter choices, never model_id or the sample's
    # windows. Standard processing and windows are frozen in its host recipe.
    compatible={k:cfg.get(k) for k in TRANSFER_KEYS}
    standard_cfg={k:cfg[k] for k in MODEL_KEYS}
    standard_cfg.update(max_nfev=cfg['max_nfev'],feff_timeout_seconds=cfg['feff_timeout_seconds'],
        feff_engine_policy=cfg['feff_engine_policy'],calibration_policy='off',
        audit_profile='reference_structure_v1',audit_role='calibration_standard',standard_cn_fixed=True,
        requested_quantities=['bond_length'],**recipe.get('standard_options',{}))
    standard_args=dict(recipe['fit_arguments'],exafs_path=str(_input_path(recipe['reference_exafs_path'])),
        cif_path=str(_input_path(recipe['reference_cif_path'])),absorber=recipe['absorber'],edge=recipe['edge'])
    identity=dict(version=VERSION,recipe=recipe,scope=scope,protocol=protocol,
        standard_arguments=standard_args,standard_config=standard_cfg,
        compatible_sample_config=compatible,runtime=runtime_identity())
    key=fingerprint(identity)
    cache=_input_path(cfg['calibration_cache_dir']) if cfg.get('calibration_cache_dir') else _input_path(arguments['exafs_path']).parent/'.xafs_calibrations'
    directory=cache/key;receipt_path=directory/'receipt.json'
    directory.mkdir(parents=True,exist_ok=True)
    try:
        lock=file_lock(directory/'lock',blocking=False)
        with lock:
            reused=receipt_path.exists()
            if reused:
                receipt=json.loads(receipt_path.read_text(encoding='utf8'))
                if receipt.get('request_sha256')!=key or receipt.get('request')!=identity:
                    _fail('Standard calibration cache identity mismatch',code='calibration_artifact_integrity')
            else:
                attempt=directory/'attempts'/uuid4().hex
                attempt.mkdir(parents=True,exist_ok=False)
                atomic_json(attempt/'request.json',identity)
                try:
                    foil=standard_fit(standard_args,standard_cfg,protocol)
                except Exception as exc:
                    failure=exc.payload if isinstance(exc,ScientificInputError) else dict(error=f'{type(exc).__name__}: {exc}')
                    atomic_json(attempt/'execution_failure.json',failure)
                    _fail('Paired foil fitting failed; no S02 was substituted',
                        standard_failure=failure,attempt_directory=str(attempt))
                from .gate import validate_scientific,remember_fit
                foil_id=remember_fit(foil)
                foil['fit_id']=foil_id
                if not foil.get('error'):
                    atomic_json(attempt/'feff_archive_mapping.json',archive_native_paths(foil,attempt))
                atomic_json(attempt/'fit.json',foil)
                gate=validate_scientific(foil)
                atomic_json(attempt/'validation.json',gate)
                receipt=dict(schema_version=VERSION,request_sha256=key,request=identity,
                    standard_fit_id=foil_id,standard_fit_file=str(attempt/'fit.json'),
                    standard_fit_sha256=digest(attempt/'fit.json'),validation_file=str(attempt/'validation.json'),
                    validation_sha256=digest(attempt/'validation.json'))
                atomic_json(receipt_path,receipt)
            foil=_read_verified(receipt,'standard_fit_file','standard_fit_sha256')
            stored_gate=_read_verified(receipt,'validation_file','validation_sha256')
            from .gate import validate_scientific
            gate=validate_scientific(foil)
            from .covariance import validate_covariance
            uncertainty=validate_covariance(foil.get('parameter_covariance') or {},foil.get('parameter_errors') or {},list((foil.get('params') or {}).keys()))
            amp=(foil.get('params') or {}).get('amp');amp_se=(foil.get('parameter_errors') or {}).get('amp')
            if (foil.get('fit_ok') is not True or gate.get('verdict') not in ('good','acceptable','caveat') or
                    stored_gate!=gate or uncertainty['status']!='available' or not finite(amp) or amp<=0 or not finite(amp_se) or amp_se<0):
                _fail('Paired foil is rejected or lacks validated amplitude uncertainty; no S02 was substituted',
                    code='standard_calibration_rejected',standard_fit_file=receipt['standard_fit_file'],
                    standard_fit_sha256=receipt['standard_fit_sha256'],standard_gate=gate,uncertainty=uncertainty)
            provenance=foil.get('input_provenance') or {};model=foil.get('scientific_model') or {}
            if (provenance.get('exafs_sha256')!=recipe['reference_exafs_sha256'] or
                    provenance.get('cif_sha256')!=recipe['reference_cif_sha256'] or
                    model.get('audit_role')!='calibration_standard' or model.get('standard_cn_fixed') is not True or
                    model.get('calibration_policy')!='off' or any(model.get(k)!=v for k,v in standard_cfg.items()) or
                    foil.get('fit_protocol')!=protocol):
                _fail('Standard output violates the fixed-CIF or model identity contract',code='calibration_artifact_integrity')
            record=dict(id='host-foil-'+key[:24],source='Host fixed-CIF paired foil fit; '+recipe['id'],
                protocol=protocol,absorber=arguments['absorber'],edge=arguments.get('edge','K'),
                review_status='provisional',state='conditional_candidate',source_gate=gate['verdict'],
                value=amp,standard_error=amp_se,reference_exafs_sha256=recipe['reference_exafs_sha256'],
                reference_cif_sha256=recipe['reference_cif_sha256'],source_fit_sha256=receipt['standard_fit_sha256'],
                standard_cn_confirmed=False,transferability_confirmed=False,compatible_model=compatible,
                sample_scope=scope,limitations=list(recipe.get('limitations',[])),
                source_fit_file=receipt['standard_fit_file'],source_fit_id=receipt['standard_fit_id'],
                calibration_recipe_id=recipe['id'],request_sha256=key)
            validate_candidate(record,absorber=arguments['absorber'],edge=arguments.get('edge','K'),
                protocol=protocol,config=cfg,sample_sha=specimen,cif_sha=structure)
            cfg['calibration_standard']=None
            cfg.update(conditional_calibration_record=record,fit_s02=amp)
            decision.update(status='conditional_applied',record_id=record['id'],assumed_denominator=None,
                workflow=dict(version=VERSION,cache_reused=reused,request_sha256=key,
                    recipe_id=recipe['id'],standard_fit_id=receipt['standard_fit_id'],
                    standard_fit_file=receipt['standard_fit_file'],standard_fit_sha256=receipt['standard_fit_sha256'],
                    standard_validation_file=receipt['validation_file'],standard_validation_sha256=receipt['validation_sha256'],
                    standard_gate=gate['verdict'],value=amp,standard_error=amp_se,protocol=protocol))
            return cfg,decision
    except OSError as exc:
        _fail('Standard calibration storage or lock unavailable',code='calibration_storage_unavailable',error_type=type(exc).__name__)
