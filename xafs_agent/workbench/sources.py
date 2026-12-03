"""Resolve reviewed summaries to their actual retained PDF blocks, never guessed pages."""
from __future__ import annotations

from functools import lru_cache
from pathlib import Path
import re

from .common import PROJECT, read, sha

KB = PROJECT / 'knowledge_base'


def compact(text):
    return re.sub(r'\s+', '', text or '')


@lru_cache(maxsize=1000)
def literature_source(source, text, source_hash):
    path = (KB / source).resolve()
    if not path.is_relative_to(KB.resolve()) or not path.is_file():
        raise ValueError('文献来源已不存在或越出知识库')
    if sha(path) != source_hash:
        raise ValueError('文献来源在本次运行中发生变化')
    document = path.read_text(encoding='utf-8')
    title = next((x.lstrip('# ').strip() for x in document.splitlines() if x.startswith('# ')), path.stem)
    match = re.search(r'(?im)^\s*DOI\s*[:：]\s*(10\.\d{4,9}/[^\s<>\]\)"，。]+)', document)
    result = dict(title=title, doi=match.group(1).rstrip('.,;') if match else None,
                  source=source, source_sha256=source_hash, text=text,
                  text_kind='curated_summary', locations=[], pdf_available=False,
                  provenance_note='知识库整理内容；页码映射只在可核实的来源记录中建立。')
    evidence = path.parent / '.evidence'
    registry_path=KB/'.kb_reviews/registry.json'
    legacy_entry=read(registry_path).get('documents',{}).get(source) if registry_path.exists() else None
    seal_files=None
    if legacy_entry:
        evidence=(KB/legacy_entry['package']).resolve()
        if not evidence.is_relative_to((KB/'.kb_reviews/packages').resolve()) or legacy_entry['text_sha256']!=source_hash:
            raise ValueError('历史文献审核包与来源文字不一致')
        if sha(evidence/'seal.json')!=legacy_entry['seal_sha256']:
            raise ValueError('历史文献封存清单散列不一致')
        seal_files=read(evidence/'seal.json')['files']
    pdf = evidence / 'source.pdf'
    if pdf.is_file() and (evidence / 'review.json').is_file() and (evidence / 'normalized.json').is_file():
        review, norm = read(evidence / 'review.json'), read(evidence / 'normalized.json')
        publication=read(evidence/'publication.json')['files'] if (evidence/'publication.json').exists() else None
        for filename in ['review.json','normalized.json','source.pdf']:
            expected=seal_files.get(filename) if seal_files else publication.get('.evidence/'+filename) if publication else None
            if expected and sha(evidence/filename)!=expected:
                raise ValueError('展示来源与入库清单不一致：'+filename)
        if review.get('normalized_sha256') != sha(evidence / 'normalized.json') or norm.get('source_sha256') != sha(pdf):
            raise ValueError('文献原页与审核记录散列不一致')
        blocks = {b['id']: b for b in norm['blocks']}
        normalized = compact(text)
        selected = []
        for claim in review.get('claims', []):
            body, heading = compact(claim.get('text')), compact(claim.get('heading'))
            if (len(body) >= 40 and (body in normalized or body[:80] in normalized)) or (len(heading) >= 12 and heading in normalized):
                selected.append(claim)
        seen = set()
        for claim in selected:
            quotes = {q['block_id']: q['quote'] for q in claim.get('source_quotes', [])}
            for bid in claim.get('source_blocks', []):
                b = blocks.get(bid)
                if not b or bid in seen:
                    continue
                seen.add(bid)
                result['locations'].append(dict(block_id=bid, page=b['page'], bbox=b.get('bbox'),
                    page_size=b.get('page_size'), quote=quotes.get(bid, b.get('text', '')),
                    mapping='reviewed_claim_to_original_block'))
        result['title']=review.get('title') or result['title']
        result['doi']=None
        doi = review.get('doi', '')
        if re.fullmatch(r'10\.\d{4,9}/\S+', doi):
            result['doi'] = doi
        result.update(pdf_available=True, _pdf_path=str(pdf), pdf_sha256=sha(pdf),
            provenance_note='整理摘录关联至审核记录指定的原文块；高亮范围是原文块，不表示中文摘要与原文逐字相同。')
    elif path.with_suffix('.pdf').is_file():
        pdf = path.with_suffix('.pdf')
        result.update(pdf_available=True, _pdf_path=str(pdf), pdf_sha256=sha(pdf),
            provenance_note='可打开来源全文；当前条目缺少可靠的片段到原页定位。')
    return result


def resolve_card(chunk, evidence_id, judgment=None):
    source = chunk['source']
    path = (KB / source).resolve()
    card = dict(literature_source(source, chunk.get('content', chunk.get('text', '')), sha(path)))
    card.update(id=evidence_id, kind='literature', chunk_id=chunk.get('id', chunk.get('chunk_id')),
                grade='historical_unclassified', supported_claim='', shared_conditions='', transfer_limits='')
    if judgment:
        card.update({k: judgment[k] for k in ('grade', 'polarity', 'supported_claim', 'shared_conditions', 'transfer_limits')})
    return card


def public_card(card):
    return {k: v for k, v in card.items() if not k.startswith('_')}


def verified_pdf_path(card):
    """Resolve public/frozen evidence by identity without persisting private paths."""
    if not card or card.get('kind') != 'literature' or not card.get('pdf_sha256'):
        raise FileNotFoundError('当前来源没有已核验PDF')
    # A report packet intentionally omits private paths. Rebuild from the pinned
    # KB source, and recheck the retained receipt rather than trusting a cache.
    literature_source.cache_clear()
    resolved = literature_source(card['source'],card['text'],card['source_sha256'])
    path = resolved.get('_pdf_path')
    if not path:
        raise FileNotFoundError('当前来源没有已核验PDF')
    if resolved.get('pdf_sha256') != card['pdf_sha256'] or sha(path) != card['pdf_sha256']:
        raise ValueError('来源PDF散列发生改变')
    return path


def render_page(path, page, boxes=()):
    import fitz
    with fitz.open(path) as doc:
        if not 1 <= page <= len(doc):
            raise ValueError('PDF页码超出范围')
        p = doc[page - 1]
        for box in boxes:
            if len(box) != 4:
                continue
            rect = fitz.Rect(box) & p.rect
            if not rect.is_empty:
                p.draw_rect(rect, color=(1, .55, .08), fill=(1, .78, .15), fill_opacity=.23, width=1)
        return p.get_pixmap(matrix=fitz.Matrix(1.55, 1.55), alpha=False).tobytes('png'), len(doc)
