"""Auditable loading of curated Markdown and sealed MinerU publications.

Raw PDFs require the structured review workflow by default. The explicitly
opted-in legacy diagnostic cache is hash-bound; status never creates files.
"""
from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import uuid

CACHE = '.kb_cache'
VERSION = 1
MIN_TEXT = 50


def _sha(data):
    return hashlib.sha256(data).hexdigest()


def _atomic_write(path, text):
    path.parent.mkdir(parents=True, exist_ok=True)
    temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
    try:
        temp.write_bytes(text.encode('utf-8'))  # hashes cover exact bytes on Windows too
        os.replace(temp, path)
    finally:
        if temp.exists():
            temp.unlink()


def _read_manifest(root):
    path = root / CACHE / 'manifest.json'
    if not path.exists():
        return {}
    data = json.loads(path.read_text(encoding='utf-8'))
    if not isinstance(data, dict) or data.get('version') != VERSION or not isinstance(data.get('pdfs'), dict):
        raise ValueError('Unsupported or invalid PDF manifest')
    return data['pdfs']


def _cache_text(root, entry, source_hash):
    if entry.get('source_sha256') != source_hash:
        raise ValueError('PDF changed; run kb sync')
    path = (root / entry['cache_file']).resolve()
    if not path.is_relative_to((root / CACHE).resolve()):
        raise ValueError('Cache path outside derived-cache directory')
    raw = path.read_bytes()
    if _sha(raw) != entry.get('text_sha256'):
        raise ValueError('Derived PDF text changed; run kb sync')
    return raw.decode('utf-8')


def _extract_pdf(path):
    import fitz
    pages = []
    with fitz.open(str(path)) as doc:
        if doc.needs_pass:
            raise ValueError('Encrypted PDF requires an accessible source')
        for i, page in enumerate(doc, 1):
            text = page.get_text(sort=True).strip()
            # Do not accept a mixed scan after extracting only its text pages.
            if len(text) < 20:
                raise ValueError(f'PDF page {i} has insufficient text; OCR or corrected Markdown required')
            pages.append(f'## PDF page {i}\n\n{text}')
    if not pages:
        raise ValueError('PDF has no pages')
    return '# ' + path.stem + '\n\n' + '\n\n'.join(pages), len(pages)


def load_documents(kb_path, *, convert=False, allow_legacy_pdf=False):
    """Return (documents, per-file receipts); convert=True only for sync/build.

    Same-stem Markdown always wins, regardless of timestamps. Cache orphans
    are not scanned, so deleted/renamed PDFs cannot leave searchable ghosts.
    allow_legacy_pdf is a diagnostic escape hatch, not the production policy.
    """
    root = Path(kb_path).resolve()
    receipts, documents, next_manifest = [], [], {}
    try:
        manifest = _read_manifest(root)
    except (OSError, ValueError, TypeError) as exc:
        # Never overwrite an invalid mapping based on a guessed empty state.
        return [], [{'source': CACHE + '/manifest.json', 'state': 'failed', 'reason': str(exc)}]
    try:
        from .legacy_review import registry
        reviewed_legacy = registry(root)
    except (OSError, ValueError, TypeError) as exc:
        return [], [{'source': '.kb_reviews/registry.json', 'state': 'failed', 'reason': str(exc)}]
    files = sorted(p for p in root.rglob('*') if p.is_file()
                   and not any(part.startswith('.') for part in p.relative_to(root).parts))
    markdown = {p.relative_to(root).with_suffix('').as_posix().casefold()
                for p in files if p.suffix.lower() == '.md'}
    seen_content = {}
    for path in files:
        ext = path.suffix.lower()
        if ext not in {'.md', '.pdf'}:
            continue
        source = path.relative_to(root).as_posix()
        receipt = {'source': source, 'state': 'ready', 'warnings': []}
        try:
            if ext == '.pdf' and path.relative_to(root).with_suffix('').as_posix().casefold() in markdown:
                receipt.update(state='skipped', reason='same_stem_markdown_is_authoritative')
                receipts.append(receipt)
                continue
            raw = path.read_bytes()
            receipt['source_sha256'] = _sha(raw)
            if ext == '.md':
                text = raw.decode('utf-8-sig')
                if source in reviewed_legacy:
                    from .legacy_review import verify
                    verify(root, source, reviewed_legacy[source])
                    receipt['review_policy'] = 'mineru-reviewed-legacy-v1'
                # Structured publications fail closed, including a removed
                # marker/sidecar. Original unmarked, curated Markdown remains
                # compatible with the existing corpus.
                elif ('<!-- mineru-reviewed-v1 -->' in text
                        or any(part.startswith('mineru_') for part in path.relative_to(root).parts)
                        or (path.parent/'.evidence/publication.json').exists()):
                    from .structured import verify_publication
                    verify_publication(path)
                    receipt['review_policy'] = 'mineru-reviewed-excerpts-v1'
            else:
                if not allow_legacy_pdf:
                    raise ValueError('Raw PDF requires MinerU/OCR structured review and publication; '
                                     'run kb sync after approval. Legacy plain text requires explicit opt-in.')
                entry = manifest.get(source, {})
                try:
                    text = _cache_text(root, entry, receipt['source_sha256'])
                except (OSError, ValueError, KeyError, TypeError):
                    if not convert:
                        raise ValueError('PDF has no current validated cache; run kb sync')
                    text, pages = _extract_pdf(path)
                    text_hash = _sha(text.encode('utf-8'))
                    cache_file = f'{CACHE}/text/{text_hash}.md'
                    _atomic_write(root / cache_file, text)
                    entry = {'source_sha256': receipt['source_sha256'],
                             'text_sha256': text_hash, 'cache_file': cache_file,
                             'pages': pages}
                    receipt['converted'] = True
                next_manifest[source] = entry
                receipt['pages'] = entry['pages']
                receipt['warnings'].append('PDF plain-text extraction: review columns, tables and formulas against source pages')
            if len(text.strip()) < MIN_TEXT:
                raise ValueError('Document has insufficient text (minimum 50 characters)')
            content_hash = _sha(text.replace('\r\n', '\n').strip().encode('utf-8'))
            # Report exact duplicates without deleting files or hiding alternate
            # sources in different domains. Deduplication policy stays explicit.
            if content_hash in seen_content:
                receipt['warnings'].append('Exact duplicate content of ' + seen_content[content_hash])
            else:
                seen_content[content_hash] = source
            receipt['characters'] = len(text)
            documents.append({'source': source, 'content': text, 'receipt': receipt})
        except Exception as exc:
            receipt.update(state='failed', reason=f'{type(exc).__name__}: {exc}')
        receipts.append(receipt)
    if convert and allow_legacy_pdf and (next_manifest or manifest):
        _atomic_write(root / CACHE / 'manifest.json',
                      json.dumps({'version': VERSION, 'pdfs': next_manifest}, ensure_ascii=False, indent=2))
    return documents, receipts
