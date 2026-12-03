"""Independent MinerU 4.0.12 / docvortex.middle 2.0 admission adapter.

The canonical review-package schema is shared with the legacy adapter; the raw
schema and producer identity remain explicitly distinct. Parsing is not review.
"""
from __future__ import annotations

import math
from pathlib import Path

from .structured import inside, read, sha, write


def _crop_frame(pdf,page_index,parsed_size):
    """Resolve PDFium clipping only when the omitted original margins are white."""
    import fitz
    import pypdfium2
    page=pdf[page_index]
    if page.rotation!=0:
        raise ValueError('Parsed layout differs from original PDF dimensions; rotated crop requires separate mapping')
    with pypdfium2.PdfDocument(pdf.name) as document:
        view=document[page_index]
        dimensions=list(view.get_size());bounds=list(view.get_bbox());view.close()
    if any(abs(a-b)>2 for a,b in zip(dimensions,parsed_size)):
        raise ValueError('Parsed layout differs from verified PDFium dimensions')
    top_left=fitz.Point(bounds[0],bounds[3])*page.transformation_matrix
    bottom_right=fitz.Point(bounds[2],bounds[1])*page.transformation_matrix
    clip=fitz.Rect(top_left,bottom_right)
    if (clip.is_empty or clip.x0<0 or clip.y0<0 or clip.x1>page.rect.x1+.001 or clip.y1>page.rect.y1+.001
            or abs(clip.width-dimensions[0])>2 or abs(clip.height-dimensions[1])>2):
        raise ValueError('Unresolved PDFium-to-original crop geometry')
    margins=[fitz.Rect(0,0,clip.x0,page.rect.y1),fitz.Rect(clip.x1,0,page.rect.x1,page.rect.y1),
             fitz.Rect(clip.x0,0,clip.x1,clip.y0),fitz.Rect(clip.x0,clip.y1,clip.x1,page.rect.y1)]
    checked=[]
    for margin in margins:
        if margin.is_empty or margin.width<=0 or margin.height<=0:continue
        pix=page.get_pixmap(matrix=fitz.Matrix(2,2),clip=margin,alpha=False)
        if any(value!=255 for value in pix.samples):
            raise ValueError('PDFium omitted nonwhite original margin content; requires source review')
        checked.append({'rect':list(margin),'matrix':2,'all_rgb_components':255})
    return [clip.x0,clip.y0],{'mode':'verified_pdfium_media_crop_intersection',
        'pdfium_bbox_pdf_coordinates':bounds,'pdfium_page_size':dimensions,
        'original_page_rect':list(page.rect),'original_clip_rect':list(clip),
        'omitted_margin_checks':checked}


def _nodes(value):
    if isinstance(value, dict):
        yield value
        for child in value.get('content', []) if isinstance(value.get('content'), list) else []:
            yield from _nodes(child)


def normalize(package):
    import fitz

    package = Path(package).resolve()
    middle_path = package / 'raw/middle_json.json'
    middle = read(middle_path)
    if middle.get('schema') != 'docvortex.middle' or middle.get('schema_version') != '2.0':
        raise ValueError('Expected docvortex.middle 2.0; do not relabel legacy output')
    metadata = middle.get('metadata', {})
    if metadata.get('producer') != {'name': 'mineru', 'version': '4.0.12'}:
        raise ValueError('Unsupported MinerU producer/version')
    if metadata.get('file_suffix') != 'pdf' or not middle.get('is_full_document'):
        raise ValueError('This adapter requires a complete PDF parse')
    receipt = read(package / 'raw/parse_receipt.json')
    source_hash = sha(package / 'source.pdf')
    if (receipt.get('status') != 'parsed' or receipt.get('source_sha256') != source_hash
            or receipt.get('middle_sha256') != sha(middle_path)
            or receipt.get('schema_validation') != 'docvortex.MiddleJson.from_dict'):
        raise ValueError('Missing or mismatched executed parser receipt')
    pages = middle.get('pages', [])
    layout = middle.get('extensions', {}).get('docvortex_layout', {})
    dimensions = {p['page_idx']: [p['width_pt'], p['height_pt']] for p in layout.get('pages', [])}
    blocks, identities = [], []
    with fitz.open(package / 'source.pdf') as pdf:
        if pdf.needs_pass or not len(pdf):
            raise ValueError('Unreadable source PDF')
        count = len(pdf)
        expected = list(range(count))
        if [p.get('page_idx') for p in pages] != expected:
            raise ValueError('Missing, reordered or duplicate original PDF pages')
        if metadata.get('document', {}).get('page_count') != count:
            raise ValueError('Physical source page count mismatch')
        if sorted(dimensions) != expected or len(dimensions) != len(layout.get('pages', [])):
            raise ValueError('Missing or duplicate PDF layout dimensions')
        rendered = receipt.get('source_page_fingerprints', [])
        if [p.get('page') for p in rendered] != list(range(1, count+1)):
            raise ValueError('Incomplete parser input page identity')
        import hashlib
        for page, fingerprint in zip(pages, rendered):
            idx = page['page_idx']
            actual_size = list(pdf[idx].rect)[2:]
            size = dimensions[idx]
            if len(size) != 2 or any(not math.isfinite(v) for v in size):
                raise ValueError('Invalid parsed page dimensions')
            offset=[0,0];frame=None
            if any(abs(v-a)>2 for v,a in zip(size,actual_size)):
                offset,frame=_crop_frame(pdf,idx,size)
            pix = pdf[idx].get_pixmap(matrix=fitz.Matrix(.5, .5), alpha=False)
            if fingerprint.get('pixels_sha256') != hashlib.sha256(pix.samples).hexdigest():
                raise ValueError('Parser input does not match the original-page rendering')
            identities.append({'page': idx+1, 'mode': 'executed_source_hash_and_exact_input_pixels',
                               'pixels_sha256': fingerprint['pixels_sha256']})
            if frame:identities[-1]['layout_coordinate_frame']=frame
            previous = -1
            for raw in page.get('blocks', []):
                index = raw.get('index')
                if not isinstance(index, int) or isinstance(index, bool) or index <= previous:
                    raise ValueError('Unordered or duplicate block index')
                previous = index
                bbox = raw.get('bbox')
                if (not isinstance(bbox, list) or len(bbox) != 4
                        or any(isinstance(v, bool) or not isinstance(v, (int,float))
                               or not math.isfinite(v) or not 0 <= v <= 1 for v in bbox)
                        or bbox[2] <= bbox[0] or bbox[3] <= bbox[1]):
                    raise ValueError('Invalid normalized source bounding box')
                texts, tables, assets = [], [], []
                for node in _nodes(raw):
                    content = node.get('content')
                    if isinstance(content, str) and content:
                        (tables if node.get('type') == 'table_body' else texts).append(content)
                    if node.get('image_url') or node.get('image_base64'):
                        raise ValueError('Admission requires materialized local image assets')
                    if node.get('image_path'):
                        asset = inside(package / 'raw', node['image_path'])
                        if not asset.is_file():
                            raise ValueError('Missing original image/table sidecar')
                        assets.append({'path':asset.relative_to(package).as_posix(), 'sha256':sha(asset)})
                blocks.append({'id': f'p{idx+1:04d}-b{index:03d}', 'page': idx+1,
                               'type': raw['type'], 'bbox': [bbox[0]*size[0]+offset[0], bbox[1]*size[1]+offset[1],
                                                              bbox[2]*size[0]+offset[0], bbox[3]*size[1]+offset[1]],
                               'bbox_unit': 'PDF points', 'raw_bbox_normalized': bbox,
                               'page_size':actual_size, 'parser_page_size':size, 'layout_origin_on_original':offset,
                               'text':'\n'.join(texts), 'table_html':tables,
                               'assets':assets, 'raw_block_index':index, 'review_status':'pending'})
    if not blocks or not any(b['text'] or b['table_html'] for b in blocks):
        raise ValueError('No usable MinerU evidence blocks')
    artifacts = {p.relative_to(package).as_posix():sha(p) for p in (package/'raw').rglob('*') if p.is_file()}
    for name in ('parser_config.json', 'invocation.json'):
        if (package/name).exists(): artifacts[name] = sha(package/name)
    result = {'schema':'mineru-review-package-v1', 'source_sha256':source_hash,
              'source_pages':count, 'parsed_pages':list(range(1,count+1)), 'page_identity':identities,
              'parser':{'name':'MinerU', 'version':'4.0.12', 'source_schema':'docvortex.middle',
                        'source_schema_version':'2.0', 'adapter':'docvortex-middle-2.0-pdf-v1',
                        'mode':middle.get('extensions',{}).get('mineru',{}).get('parse_mode')},
              'blocks':blocks, 'artifacts':artifacts}
    if (package/'source_provenance.json').exists():
        result['source_provenance']=read(package/'source_provenance.json')
        for path in [package/'source_provenance.json',package/'conversion_receipt.json',
                     *list((package/'original_source').rglob('*'))]:
            if path.is_file():result['artifacts'][path.relative_to(package).as_posix()]=sha(path)
        verify_converted_source(package,result)
    write(package/'normalized.json', result)
    return result


def verify_converted_source(package,norm):
    """Bind derived PDF evidence to the exact preserved non-PDF original."""
    package=Path(package)
    record=norm.get('source_provenance')
    if not record or record!=read(package/'source_provenance.json'):
        raise ValueError('Converted PDF lacks a bound original-source provenance record')
    if record.get('schema')!='converted-original-source-v1':raise ValueError('Unsupported conversion provenance')
    original=inside(package,record['original_path'])
    if sha(original)!=record['original_sha256']:
        raise ValueError('Converted PDF original document identity mismatch')
    receipt=read(package/'conversion_receipt.json')
    if (receipt.get('status')!='converted' or receipt.get('source_sha256')!=record['original_sha256']
            or receipt.get('pdf_sha256')!=norm['source_sha256']
            or receipt.get('pdf_pages')!=norm['source_pages']
            or receipt.get('original_pages_or_slides')!=norm['source_pages']):
        raise ValueError('Converted PDF is not tied to complete original page/slide coverage')
    for path in (original,package/'conversion_receipt.json',package/'source_provenance.json'):
        rel=path.relative_to(package).as_posix()
        if norm['artifacts'].get(rel)!=sha(path):raise ValueError('Conversion provenance artifact is not sealed')
