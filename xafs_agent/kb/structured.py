"""MinerU staging -> source-bound review -> atomic publication.

Only reviewed excerpts enter retrieval. Raw blocks, images and rejected claims
remain evidence, not searchable assertions. The installed legacy 1.3.12 schema
is deliberately pinned; a new MinerU schema needs a separately tested adapter.
Review is an explicit scientific act, never inferred from parser success.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import os
from pathlib import Path
import re
import shutil
import subprocess
import uuid

MARKER = '<!-- mineru-reviewed-v1 -->'


def sha(path):
    return hashlib.sha256(Path(path).read_bytes()).hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, value):
    Path(path).write_bytes((json.dumps(value, ensure_ascii=False, indent=2)+'\n').encode('utf-8'))


def inside(root, relative):
    root = Path(root).resolve()
    p = (root / relative).resolve()
    if not p.is_relative_to(root) or p == root:
        raise ValueError('Evidence path escapes package')
    return p


def _spans(block):
    for line in block.get('lines', []):
        yield from line.get('spans', [])
    for child in block.get('blocks', []):
        yield from _spans(child)


def parse_pdf(source, package, executable, config):
    """Run local MinerU with a whitelisted offline configuration, then stage.

    A nonzero exit or missing/corrupt output is always an error. Never publishes.
    Failure logs stay in the package for diagnosis.
    """
    package = Path(package).resolve()
    package.mkdir(parents=True, exist_ok=False)
    settings = read(config)
    allowed = {'models-dir', 'device-mode', 'layout-config', 'formula-config',
               'table-config', 'layoutreader-model-dir'}
    if set(settings) - allowed or not settings.get('table-config', {}).get('enable'):
        raise ValueError('Use a local-only config with table recognition enabled; no API configuration')
    shutil.copy2(source, package/'source.pdf')
    write(package/'parser_config.json', settings)
    env = dict(os.environ, MINERU_TOOLS_CONFIG_JSON=str(package/'parser_config.json'),
               HF_HUB_OFFLINE='1', TRANSFORMERS_OFFLINE='1', PYTHONIOENCODING='utf-8')
    command = [str(executable), '-p', str(package/'source.pdf'), '-o', str(package/'raw'), '-m', 'auto']
    write(package/'invocation.json', {'command': command, 'offline': True})
    with (package/'parser.log').open('w', encoding='utf-8') as log:
        result = subprocess.run(command, env=env, stdout=log, stderr=subprocess.STDOUT, timeout=1800)
    if result.returncode:
        raise ValueError('MinerU failed; inspect parser.log')
    result = normalize(package)
    write(package/'review.json', dict(status='pending', normalized_sha256=sha(package/'normalized.json'),
          title='', doi='', reviewer='', business_relevance='', limitations='', claims=[]))
    return result


def normalize(package, *, page_start=1):
    """Consume actual CLI artifacts; exit code alone is not a success signal.

    page_start is 1-based ORIGINAL PDF page for a contiguous parsed subset.
    Raw page_idx is subset-relative in magic-pdf 1.3.12.
    """
    import fitz
    package = Path(package).resolve()
    source = package/'source.pdf'
    raw = package/'raw'
    middles = list(raw.rglob('*_middle.json'))
    lists = list(raw.rglob('*_content_list.json'))
    if len(middles) != 1 or len(lists) != 1:
        raise ValueError('MinerU did not produce exactly one middle and content list; inspect parser.log')
    middle = read(middles[0])
    content = read(lists[0])
    if middle.get('_version_name') != '1.3.12':
        raise ValueError('Unsupported MinerU schema/version (expected magic-pdf 1.3.12)')
    pages = middle.get('pdf_info', [])
    page_identity = []
    with fitz.open(source) as pdf:
        page_count = len(pdf)
        if page_start < 1 or not pages or page_start+len(pages)-1 > page_count:
            raise ValueError('Invalid original-page mapping')
        dimensions = [list(pdf[i].rect)[2:] for i in range(page_count)]
        origins = list(raw.rglob('*_origin.pdf'))
        if len(origins) != 1:
            raise ValueError('Missing unique MinerU origin PDF for page identity verification')
        with fitz.open(origins[0]) as origin:
            if len(origin) != len(pages):
                raise ValueError('Parsed origin page count differs from layout output')
            for idx in range(len(origin)):
                # Match rendered original pages, not just dimensions or caller
                # offsets (most scientific pages have identical dimensions).
                a = pdf[page_start-1+idx].get_pixmap(matrix=fitz.Matrix(0.5,0.5), alpha=False)
                b = origin[idx].get_pixmap(matrix=fitz.Matrix(0.5,0.5), alpha=False)
                if (a.width,a.height,a.samples) != (b.width,b.height,b.samples):
                    # MinerU copies pages into a new PDF. Catalog-level colour
                    # settings can change rendering even with identical page
                    # content. Reproduce that copy exactly; never use a fuzzy
                    # pixel threshold that could accept a changed table digit.
                    with fitz.open() as copied:
                        copied.insert_pdf(pdf, from_page=page_start-1+idx, to_page=page_start-1+idx)
                        c = copied[0].get_pixmap(matrix=fitz.Matrix(0.5,0.5), alpha=False)
                        if (c.width,c.height,c.samples) != (b.width,b.height,b.samples):
                            raise ValueError('MinerU origin does not match stated original-page mapping')
                    page_identity.append(dict(page=page_start+idx, mode='exact_page_copy_pixels',
                        note='Original-document rendering differs; review original PDF for colour-sensitive claims.'))
                else:
                    page_identity.append(dict(page=page_start+idx, mode='exact_original_pixels'))
    if sorted(p.get('page_idx', -1) for p in pages) != list(range(len(pages))):
        raise ValueError('Non-contiguous or duplicate MinerU page indices')
    if not isinstance(content, list) or not content:
        raise ValueError('Empty MinerU content list')
    if any(not isinstance(c.get('page_idx'), int) or c['page_idx'] not in range(len(pages)) for c in content):
        raise ValueError('Content list page outside parsed range')
    blocks = []
    for page in pages:
        n = page_start+page['page_idx']
        if page.get('need_drop'):
            raise ValueError(f'MinerU marked original page {n} for dropping')
        if any(abs(a-b) > 2 for a,b in zip(page['page_size'], dimensions[n-1])):
            raise ValueError('Original and parsed page dimensions differ')
        for i, block in enumerate(page.get('preproc_blocks', [])):
            spans = list(_spans(block))
            assets = []
            for span in spans:
                if span.get('image_path'):
                    asset = inside(middles[0].parent/'images', span['image_path'])
                    if not asset.is_file():
                        raise ValueError(f'Missing image/table crop: {asset.name}')
                    assets.append(dict(path=asset.relative_to(package).as_posix(), sha256=sha(asset)))
            blocks.append(dict(id=f'p{n:04d}-b{i:03d}', page=n, type=block['type'],
                bbox=block.get('bbox'), page_size=page['page_size'],
                text='\n'.join(s['content'] for s in spans if s.get('content')),
                table_html=[s['html'] for s in spans if s.get('html')], assets=assets,
                raw_block_index=i, review_status='pending'))
    if not blocks:
        raise ValueError('MinerU produced no usable layout blocks')
    # Every referenced crop in the second representation must exist, too.
    for entry in content:
        if entry.get('img_path'):
            asset = inside(lists[0].parent, entry['img_path'])
            if not asset.is_file():
                raise ValueError('Content list references missing crop')
    result = dict(schema='mineru-review-package-v1', source_sha256=sha(source),
        page_identity=page_identity,
        source_pages=page_count, parsed_pages=list(range(page_start, page_start+len(pages))),
        parser=dict(name='magic-pdf / MinerU', version='1.3.12', mode=middle.get('_parse_type'),
                    adapter='legacy-middle-preproc-v1'), blocks=blocks,
        artifacts={p.relative_to(package).as_posix(): sha(p) for p in raw.rglob('*') if p.is_file()})
    config = package/'parser_config.json'
    if config.exists():
        result['artifacts']['parser_config.json'] = sha(config)
    write(package/'normalized.json', result)
    return result


def validate(package, *, review_override=None):
    package = Path(package).resolve()
    norm = read(package/'normalized.json')
    # Per-claim diagnosis may supply a review, but final publication always
    # re-reads the saved review and enforces every gate.
    review = read(package/'review.json') if review_override is None else review_override
    if norm['schema'] != 'mineru-review-package-v1' or sha(package/'source.pdf') != norm['source_sha256']:
        raise ValueError('Source PDF identity mismatch')
    if norm.get('source_provenance') or (package/'source_provenance.json').exists():
        from .mineru4 import verify_converted_source
        verify_converted_source(package,norm)
    if review.get('normalized_sha256') != sha(package/'normalized.json'):
        raise ValueError('Review is not bound to this normalized extraction')
    if review.get('status') != 'approved_excerpts' or not review.get('business_relevance'):
        raise ValueError('Business screening and excerpt approval required')
    if not review.get('reviewer') or not review.get('limitations') or not review.get('title') or not review.get('doi'):
        raise ValueError('Missing reviewer, source identity or scope limitations')
    for rel, digest in norm['artifacts'].items():
        if sha(inside(package, rel)) != digest:
            raise ValueError('Parser artifact identity mismatch: '+rel)
    blocks = {b['id']: b for b in norm['blocks']}
    if review.get('reviewer_type') == 'deepseek_v4_flash' and review.get('document_type') == 'supplement':
        from .admission import verify_source_relation
        verify_source_relation(package, norm, review)
    accepted = []
    ids = set()
    for claim in review['claims']:
        if claim['id'] in ids:
            raise ValueError('Duplicate claim id')
        ids.add(claim['id'])
        if claim.get('status') != 'accepted':
            if not claim.get('reason'):
                raise ValueError('Deferred/rejected claim needs a reason')
            continue
        if review.get('reviewer_type') == 'deepseek_v4_flash':
            from .admission import verify_model_evidence
            verify_model_evidence(package, norm, review, claim)
            if review.get('scope_review'):
                from .admission import verify_scope_evidence
                verify_scope_evidence(package, review, claim)
        if not claim.get('source_blocks') or any(b not in blocks for b in claim['source_blocks']):
            raise ValueError('Claim references absent source blocks')
        pages = sorted({blocks[b]['page'] for b in claim['source_blocks']})
        seen = set()
        for render in claim.get('visual_checks', []):
            if render.get('page') not in pages or sha(inside(package, render['path'])) != render['sha256']:
                raise ValueError('Invalid original-page visual evidence')
            seen.add(render['page'])
        if set(pages) != seen:
            raise ValueError('Each cited page needs a verified original-page render')
        if not claim.get('text') or not claim.get('conditions') or not claim.get('verification_note'):
            raise ValueError('Missing reviewed text, conditions or verification note')
        for check in ('numbers', 'units', 'conditions', 'figure_table_binding'):
            if claim.get('checks', {}).get(check) not in ('verified', 'not_applicable'):
                raise ValueError('Unresolved evidence check: '+check)
        for number in claim.get('quantities', []):
            required = ('quantity', 'source_value', 'value', 'unit', 'conditions', 'verification')
            if any(number.get(k) is None or isinstance(number.get(k), bool)
                   or not str(number.get(k, '')).strip() for k in required) or number['verification'] != 'visual':
                raise ValueError('Unverified numerical field')
            allowed = {'distance': {'Å'}, 'k_range': {'Å^-1'}, 'coordination': {'1'},
                       'potential': {'V'}, 'temperature': {'°C'}, 'energy': {'eV'}, 'k_weight': {'1'}}
            if number['quantity'] in allowed and number['unit'] not in allowed[number['quantity']]:
                raise ValueError('Quantity/unit mismatch; quarantine, do not silently correct')
            if number['source_value'] != number['value'] and not number.get('correction_reason'):
                raise ValueError('Numerical correction needs an explicit reason')
        if claim.get('table'):
            table = claim['table']
            if not table.get('headers') or not table.get('rows') or not table.get('caption') or not table.get('footnotes'):
                raise ValueError('Reviewed table needs headers, rows, caption and footnote disposition')
            if any(len(r) != len(table['headers']) for r in table['rows']):
                raise ValueError('Unequal table row widths')
            if not any(blocks[b]['type'] == 'table' for b in claim['source_blocks']):
                raise ValueError('Reviewed table lacks a source table binding')
        accepted.append((claim, pages))
    if not accepted:
        raise ValueError('No accepted evidence to publish')
    return norm, review, accepted


def markdown(package):
    norm, review, accepted = validate(package)
    lines = [MARKER, '# '+review['title'], '', 'DOI: '+review['doi'], '',
             '范围 / Scope: '+review['limitations'], '',
             '审核方式: '+review['reviewer']+'；仅以下已核验摘录进入检索。', '']
    for claim, pages in accepted:
        lines += ['## '+claim['heading'], '', claim['text'], '', '适用条件 / Conditions: '+claim['conditions'], '']
        for q in claim.get('quantities', []):
            lines += [f"核验数值 / Reviewed value: {q['quantity']} = {q['value']} {q['unit']}; {q['conditions']}.", '']
        if claim.get('table'):
            t = claim['table']
            cell = lambda v: str(v).replace('|', '\\|').replace('\n', ' ')
            lines += [t['caption'], '', '| '+' | '.join(map(cell, t['headers']))+' |',
                      '| '+' | '.join('---' for _ in t['headers'])+' |']
            lines += ['| '+' | '.join(map(cell, r))+' |' for r in t['rows']]
            lines += ['', '表注 / Footnotes: '+t['footnotes'], '']
        binding = ', '.join(claim.get('figure_table_labels', [])) or '正文 / text'
        lines += [f"证据定位: PDF page {', '.join(map(str,pages))}; {binding}; claim {claim['id']}. "
                  f"[原始PDF](.evidence/source.pdf)；[结构化审核](.evidence/review.json)。", '']
    return '\n'.join(lines)


def publish(package, kb_root, slug, *, reviewed_predecessors=()):
    if not re.fullmatch(r'[a-z0-9][a-z0-9_-]{2,70}', slug):
        raise ValueError('Use a short lowercase slug')
    package, root = Path(package).resolve(), Path(kb_root).resolve()
    text = markdown(package)
    parent = root/'electrocatalysis/literature'
    parent.mkdir(parents=True, exist_ok=True)
    dest = parent/('mineru_'+slug)
    if dest.exists():
        raise FileExistsError('Refusing to overwrite an existing reviewed publication')
    source_hash = sha(package/'source.pdf')
    predecessors = {inside(root, relative) for relative in reviewed_predecessors}
    for prior_pdf in predecessors:
        if prior_pdf.name != 'source.pdf' or sha(prior_pdf) != source_hash:
            raise ValueError('A reviewed predecessor must bind to the same original PDF')
    for existing in root.rglob('*.pdf'):
        if any(part.startswith('.stage_') for part in existing.relative_to(root).parts):
            continue
        # A paired main article is supporting provenance for an SI package,
        # not an already-published primary source. It must not block its own
        # later admission as an independently reviewed main article.
        if (existing.name == 'main.pdf' and existing.parent.name == 'related'
                and existing.parent.parent.name == '.evidence'):
            continue
        if existing.resolve() not in predecessors and sha(existing) == source_hash:
            raise ValueError('Identical source PDF already in knowledge base: '+existing.relative_to(root).as_posix())
    stage = parent/('.stage_'+uuid.uuid4().hex)
    try:
        shutil.copytree(package, stage/'.evidence')
        (stage/'reviewed.md').write_bytes(text.encode('utf-8'))
        integrity = {p.relative_to(stage).as_posix(): sha(p) for p in stage.rglob('*') if p.is_file()}
        write(stage/'.evidence/publication.json', dict(schema=1, files=integrity))
        verify_publication(stage/'reviewed.md')
        os.rename(stage, dest)  # atomic visibility; hidden stage cannot enter loader
    finally:
        if stage.exists():
            if stage.resolve().parent != parent.resolve() or not stage.name.startswith('.stage_'):
                raise ValueError('Unexpected temporary publication path; refusing cleanup')
            shutil.rmtree(stage)  # generated temporary path, never user-supplied
    return dest/'reviewed.md'


def verify_publication(md_path):
    md_path = Path(md_path)
    package = md_path.parent/'.evidence'
    seal = read(package/'publication.json')
    if seal.get('schema') != 1 or 'reviewed.md' not in seal['files']:
        raise ValueError('Invalid reviewed-publication seal')
    required = {'.evidence/source.pdf', '.evidence/normalized.json', '.evidence/review.json'}
    if not required <= set(seal['files']):
        raise ValueError('Publication seal omits required evidence')
    for rel, digest in seal['files'].items():
        if sha(inside(md_path.parent, rel)) != digest:
            raise ValueError('Reviewed publication changed: '+rel)
    expected = markdown(package)
    if md_path.read_bytes() != expected.encode('utf-8'):
        raise ValueError('Published text differs from approved excerpts')


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('command', choices=['parse', 'normalize', 'validate', 'publish'])
    p.add_argument('--package', required=True)
    p.add_argument('--source')
    p.add_argument('--executable', default='magic-pdf')
    p.add_argument('--config')
    p.add_argument('--page-start', type=int, default=1)
    p.add_argument('--kb-dir', default='knowledge_base')
    p.add_argument('--slug')
    a = p.parse_args()
    if a.command == 'parse':
        if not a.source or not a.config:
            p.error('parse requires --source and --config')
        r = parse_pdf(a.source, a.package, a.executable, a.config)
        print(json.dumps(dict(status='pending_review', blocks=len(r['blocks']), pages=r['parsed_pages'])))
    elif a.command == 'normalize':
        r = normalize(a.package, page_start=a.page_start)
        print(json.dumps(dict(blocks=len(r['blocks']), pages=r['parsed_pages'])))
    elif a.command == 'validate':
        _, _, accepted = validate(a.package)
        print(json.dumps(dict(accepted_claims=len(accepted))))
    else:
        print(publish(a.package, a.kb_dir, a.slug or ''))


if __name__ == '__main__':
    main()
