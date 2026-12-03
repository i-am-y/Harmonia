"""Run the paper workflow from an explicitly confirmed case manifest."""
from __future__ import annotations

import argparse
import json
import os
from pathlib import Path
import re
from shutil import copy2
import time
from typing import Literal

from pydantic import Field

from ..science.integrity import finite
from .contracts import FitOptions, Sample, Strict, Summary


class CandidateModel(Strict):
    cif: Path
    absorber: str
    source: str = Field(min_length=1, max_length=400)
    sha256: str = Field(pattern=r'^[a-f0-9]{64}$')


class PaperCase(Strict):
    sample: Sample
    spectrum: Path
    fit: FitOptions
    candidate_cif: Path | None = None
    candidate_id: str | None = None
    l1_memory_mode: Literal['baseline', 'progressive'] = 'progressive'
    fit_constraints: Literal['native', 'bounded'] = 'native'


def validate_fixed_window(options):
    for low, high in (('kmin', 'kmax'), ('rmin', 'rmax')):
        if not (finite(options.get(low)) and finite(options.get(high)) and options[low] < options[high]):
            raise ValueError(f'Provide a fixed {low} < {high} before the first fit')
    if options.get('compare_candidates') and options.get('model_id') is not None:
        raise ValueError('Leave model_id open to compare candidate models on the fixed window')


def load_case(path, catalog_path=None):
    from .common import read, sha

    path = Path(path).resolve(strict=True)
    case = PaperCase.model_validate(read(path))
    validate_fixed_window(case.fit.model_dump())
    if (case.candidate_cif is None) == (case.candidate_id is None):
        raise ValueError('Supply either candidate_cif or a reviewed candidate_id')
    spectrum = (path.parent / case.spectrum).resolve(strict=True)
    if case.candidate_cif is not None:
        candidate = (path.parent / case.candidate_cif).resolve(strict=True)
        return case, spectrum, candidate, {'kind': 'user_supplied_candidate', 'sha256': sha(candidate)}
    if catalog_path is None:
        raise ValueError('Specify --catalog to resolve candidate_id')
    catalog_path = Path(catalog_path).resolve(strict=True)
    models = read(catalog_path)['candidates']
    if case.candidate_id not in models:
        raise ValueError(f'Unknown candidate_id {case.candidate_id}')
    entry = CandidateModel.model_validate(models[case.candidate_id])
    if entry.absorber != case.sample.absorber:
        raise ValueError('The registered candidate belongs to a different absorber')
    candidate = (catalog_path.parent / entry.cif).resolve(strict=True)
    if sha(candidate) != entry.sha256:
        raise ValueError('Registered candidate CIF hash mismatch')
    return case, spectrum, candidate, {
        'kind': 'catalog_candidate', 'id': case.candidate_id, 'source': entry.source,
        'sha256': entry.sha256,
    }


def prepare_case(case, spectrum, candidate, candidate_model, *, check_only=False):
    from .assets import preview, validate_role
    from .common import ROOT, sha, uid, write

    identifier = uid('sample')
    folder = ROOT / 'samples' / identifier
    attachments = []
    for path, role in ((spectrum, 'EXAFS'), (candidate, 'CIF')):
        if path.stat().st_size > 64 * 1024 * 1024:
            raise ValueError('The attachment exceeds 64 MiB')
        digest = sha(path)
        if role == 'CIF' and candidate_model['sha256'] != digest:
            raise ValueError('Candidate CIF changed after selection')
        parsed = preview(path, role)
        validate_role(role, parsed)
        attachment_id = uid('asset')
        name = re.sub(r'[^\w.\- ]', '_', path.stem)[:120] + path.suffix
        relative = Path('attachments') / attachment_id / name
        if not check_only:
            target = folder / relative
            target.parent.mkdir(parents=True)
            copy2(path, target)
            if sha(target) != digest:
                raise ValueError('Attachment changed while preparing the frozen inputs')
        entry = dict(id=attachment_id, name=name, role=role, file=relative.as_posix(),
                     sha256=digest, preview=parsed, status='ready',
                     sample_state='measured sample' if role == 'EXAFS' else 'candidate structural model')
        if role == 'CIF':
            entry['candidate_model'] = candidate_model
        attachments.append(entry)
    if check_only:
        return None
    from .pipeline import input_hash

    sample = dict(id=identifier, sample=case.sample.model_dump(), attachments=attachments,
                  created_at=time.time(), replay=False)
    summary = Summary(overview=f"User-confirmed input manifest for {case.sample.name}.",
                      facts=[], missing_information=[]).model_dump()
    sample['summary'] = dict(confirmed=True, input_hash=input_hash(sample), summary=summary,
                             confirmed_at=time.time(), seconds=0.0)
    write(folder / 'record.json', sample)
    return folder


def main(argv=None):
    from dotenv import load_dotenv

    parser = argparse.ArgumentParser(description='Run Harmonia with frozen fit windows and WeKnora evidence')
    parser.add_argument('case', type=Path, help='Confirmed sample and four window bounds in a JSON manifest')
    parser.add_argument('--catalog', type=Path, help='Optional catalogue of reviewed candidate CIFs')
    parser.add_argument('--workdir', type=Path, default=Path('.harmonia-workbench'))
    parser.add_argument('--check-inputs', action='store_true', help='Validate inputs locally')
    args = parser.parse_args(argv)
    load_dotenv(Path.cwd() / '.env', override=False)
    os.environ['XAFS_WORKBENCH_DATA'] = str(args.workdir.resolve())
    try:
        case, spectrum, candidate, origin = load_case(args.case, args.catalog)
        if args.check_inputs:
            prepare_case(case, spectrum, candidate, origin, check_only=True)
            print(json.dumps({'status': 'inputs_valid', 'candidate': origin}, ensure_ascii=False))
            return 0
        for name in ('XAFS_WEKNORA_ROOT', 'XAFS_WEKNORA_ACCOUNT_FILE'):
            if not os.environ.get(name):
                raise ValueError(f'Set {name} for the reviewed WeKnora library')
        if not Path(os.environ['XAFS_WEKNORA_ACCOUNT_FILE']).expanduser().is_file():
            raise ValueError('XAFS_WEKNORA_ACCOUNT_FILE must point to your private WeKnora account file')
        from .model import configuration
        from .pipeline import knowledge, start_run, tokenizer

        configuration()
        tokenizer()
        with knowledge(paper=True).pin():
            pass
        folder = prepare_case(case, spectrum, candidate, origin)
        profile = dict(window_policy='fixed_before_first_fit', l1_memory_mode=case.l1_memory_mode,
                       fit_constraints=case.fit_constraints)
        result = start_run(folder, case.fit.model_dump(), paper_profile=profile, inline=True)
    except (OSError, ValueError, KeyError, RuntimeError) as exc:
        parser.error(str(exc))
    print(json.dumps({key: result[key] for key in ('id', 'status')}, ensure_ascii=False))
    return 0 if result['status'] == 'complete' else 1


if __name__ == '__main__':
    raise SystemExit(main())
