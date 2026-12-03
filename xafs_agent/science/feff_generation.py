"""Opt-in, traceable FEFF6L fallback; invalid structures never reach this layer."""
from __future__ import annotations
import hashlib
import importlib.metadata
import json
from pathlib import Path
import tempfile

POLICIES = ('feff8l', 'feff8l_then_feff6l')

def validate_policy(policy):
    if policy not in POLICIES:
        raise ValueError('feff_engine_policy must be feff8l or feff8l_then_feff6l')
    return policy

def digest(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()

def binaries(engine):
    from larch.xafs.feffrunner import find_exe, FeffRunner
    names = ['feff6l'] if engine == 'feff6l' else ['feff8l_'+n for n in FeffRunner.Feff8l_modules]
    result = []
    for name in names:
        path = find_exe(name)
        result.append({'name': name, 'path': str(path) if path else None,
                       'sha256': digest(path) if path else None})
    return result

def generate_for_site(arguments, config, site):
    from larch.xrd.structure2feff import structure2feffinp
    from .feff_execution import generate
    from .scientific_protocol import ScientificInputError
    policy = validate_policy(config.get('feff_engine_policy', 'feff8l'))
    work = Path(tempfile.mkdtemp(prefix='feff_science_'))
    receipt = {'schema_version': 'xafs-feff-generation-v1', 'policy': policy,
        'cif_sha256': digest(arguments['cif_path']), 'absorber': arguments['absorber'],
        'edge': arguments['edge'], 'site_index': site['site_index'], 'site_weight': site['weight'],
        'cluster_size': max(6., config['candidate_rmax']), 'rng_seed': 0,
        'larch_version': importlib.metadata.version('xraylarch'), 'attempts': []}
    engines = ('feff8l',) if policy == 'feff8l' else ('feff8l', 'feff6l')
    for engine in engines:
        engine_work = work if policy == 'feff8l' else work / engine
        engine_work.mkdir(exist_ok=True)
        text = structure2feffinp(Path(arguments['cif_path']).read_text(encoding='utf-8'),
            absorber=arguments['absorber'], edge=arguments['edge'], site_index=site['site_index'],
            cluster_size=receipt['cluster_size'], fmt='cif', rng_seed=0, version8=engine == 'feff8l')
        input_path = engine_work / 'feff.inp'
        input_path.write_text(text, encoding='utf-8')
        attempt = {'engine': engine, 'input_path': str(input_path), 'input_sha256': digest(input_path),
                   'binaries': binaries(engine)}
        try:
            attempt['execution'] = generate(str(input_path), str(engine_work), config['feff_timeout_seconds'], engine=engine)
            attempt['status'] = 'paths_generated'
            attempt['path_files'] = [{'path': str(p), 'sha256': digest(p)}
                for p in sorted(engine_work.glob('feff[0-9]*.dat'))]
            receipt['attempts'].append(attempt)
            receipt.update(status='paths_generated', selected_engine=engine,
                selected_input_sha256=attempt['input_sha256'], fallback_used=engine == 'feff6l',
                input_generator='Larch structure2feffinp version8 flag; same explicit CIF/site/radius/seed')
            (work / 'generation_receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
            return str(engine_work), receipt
        except ScientificInputError as exc:
            attempt.update(status='generation_failed', error=exc.payload)
            receipt['attempts'].append(attempt)
            receipt['status'] = 'generation_failed'
            (work / 'generation_receipt.json').write_text(json.dumps(receipt, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
            if engine == 'feff6l':
                raise ScientificInputError(dict(exc.payload, error_code='feff_fallback_exhausted',
                    generation_receipt=str(work / 'generation_receipt.json'),
                    failed_engines=[a['engine'] for a in receipt['attempts']],
                    native_last_error=exc.payload)) from exc
            # A timeout exhausts this engine's budget; it is not an invitation
            # to spend another budget silently. Syntax/CIF errors occur above.
            if policy != 'feff8l_then_feff6l' or exc.payload.get('error_code') != 'feff_generation_failed':
                payload = dict(exc.payload, generation_receipt=str(work / 'generation_receipt.json'))
                raise ScientificInputError(payload) from exc
    raise ScientificInputError({'error': 'Both FEFF engines failed to generate paths',
        'error_code': 'feff_fallback_exhausted', 'stage': 'feff_generation', 'retryable': False,
        'fit_ok': False, 'generation_receipt': str(work / 'generation_receipt.json'), 'attempts': receipt['attempts']})
