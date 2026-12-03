"""Bounded attachment previews; the scientific reader still owns fit inputs."""
from __future__ import annotations

import csv
import io
import json
import math
from pathlib import Path
import re
import zipfile
from xml.etree import ElementTree

from .common import sha

EXTENSIONS = {'.dat', '.txt', '.csv', '.tsv', '.xdi', '.cif', '.png', '.jpg', '.jpeg',
              '.webp', '.pdf', '.xlsx', '.docx', '.md', '.json', ''}
ROLES = {'EXAFS', 'CIF', 'XPS', 'XRD', 'ELECTROCHEMISTRY', 'REFERENCE', 'NOTES'}


def validate_role(role,parsed):
    if role=='EXAFS' and parsed['kind']!='table':
        raise ValueError('EXAFS主输入需要至少两列数值谱数据；图片和说明请作为参考资料上传')
    if role=='CIF' and parsed['kind']!='structure':
        raise ValueError('CIF主输入需要可解析的候选晶体结构')


def text_file(path):
    raw = Path(path).read_bytes()
    for encoding in ['utf-8-sig', 'gb18030']:
        try:
            return raw.decode(encoding)
        except UnicodeDecodeError:
            pass
    raise ValueError('无法识别文本编码，请提供UTF-8或GB18030文本')


def table_preview(text):
    rows, line_numbers, header = [], [], []
    for number, line in enumerate(text.splitlines(), 1):
        line = line.strip()
        if not line or line.startswith(('#', ';', '!')):
            if line:
                header.append(line[:500])
            continue
        parts = re.split(r'[,\t\s]+', line)
        try:
            values = [float(x) for x in parts]
        except ValueError:
            if len(header) < 12:
                header.append(line[:500])
            continue
        if len(values) >= 2 and all(math.isfinite(x) for x in values):
            rows.append(values)
            line_numbers.append(number)
        if len(rows) > 200000:
            raise ValueError('预览超过200000行，请拆分资料；原始输入尚未交给拟合器')
    if not rows:
        return None
    width = max(set(map(len, rows)), key=lambda w: sum(len(r) == w for r in rows))
    selected = [(r, n) for r, n in zip(rows, line_numbers) if len(r) == width]
    stride = max(1, math.ceil(len(selected) / 2200))
    sampled = selected[::stride]
    return dict(kind='table', rows=[r for r, _ in sampled], line_numbers=[n for _, n in sampled],
        total_rows=len(selected), columns=width, preview_stride=stride, header=header[:12],
        column_ranges=[[min(r[i] for r, _ in selected), max(r[i] for r, _ in selected)] for i in range(width)],
        note='预览可能等间隔抽样；拟合始终读取完整原文件。列名、单位和处理状态需由用户核对。')


def cif_preview(path):
    from pymatgen.core import Structure
    structure = Structure.from_file(str(path))
    if len(structure) > 2000:
        raise ValueError('结构超过2000个位点，首版仅支持更小的CIF结构')
    atoms = [dict(element=str(site.specie) if site.is_ordered else site.species_string,
                  xyz=site.coords.tolist(), fractional=site.frac_coords.tolist()) for site in structure]
    return dict(kind='structure', formula=structure.composition.reduced_formula,
        lattice=structure.lattice.matrix.tolist(), atoms=atoms,
        note='用户输入的候选晶体模型；三维预览不代表结构已经获得实验验证。')


def preview(path, role):
    path = Path(path)
    ext = path.suffix.lower()
    if ext not in EXTENSIONS:
        raise ValueError('首版不支持此文件格式')
    if role not in ROLES:
        raise ValueError('未知的表征类型')
    if role == 'CIF' and ext != '.cif':
        raise ValueError('CIF附件需要.cif文件')
    if ext in {'.png', '.jpg', '.jpeg', '.webp'}:
        from PIL import Image
        with Image.open(path) as image:
            image.verify()
        with Image.open(path) as image:
            return dict(kind='image', width=image.width, height=image.height,
                        note='图像辅助解释；精确参数以原始数据或确认的处理结果为准。')
    if ext == '.cif':
        return cif_preview(path)
    if ext == '.pdf':
        import fitz
        with fitz.open(path) as doc:
            if doc.is_encrypted:
                raise ValueError('请提供未加密的PDF')
            pages = [dict(page=i + 1, text=doc[i].get_text()[:16000]) for i in range(min(len(doc), 40))]
            return dict(kind='pdf', page_count=len(doc), text_pages=pages,
                text_preview='\n'.join(p['text'] for p in pages)[:50000],
                note='提取前40页可读文本，原PDF完整保留；扫描页可送图像理解，未解析部分明确保留。')
    if ext == '.xlsx':
        from openpyxl import load_workbook
        book = load_workbook(path, read_only=True, data_only=True)
        sheets = []
        for sheet in list(book)[:8]:
            rows = [[v if isinstance(v, (str, int, float, bool, type(None))) else str(v)
                     for v in row[:30]] for _, row in zip(range(1000), sheet.values)]
            sheets.append(dict(name=sheet.title, rows=rows, declared_rows=sheet.max_row))
        book.close()
        return dict(kind='spreadsheet', sheets=sheets, note='每张表最多预览1000行、30列，最多8张表；原文件完整保留。')
    if ext == '.docx':
        with zipfile.ZipFile(path) as archive:
            info = archive.getinfo('word/document.xml')
            if info.file_size > 20 * 1024 * 1024:
                raise ValueError('Word正文过大')
            node = ElementTree.fromstring(archive.read(info))
        text = '\n'.join(x.text or '' for x in node.iter() if x.tag.endswith('}t'))
        return dict(kind='text', text=text[:60000], truncated=len(text) > 60000)
    text = text_file(path)
    table = table_preview(text)
    return table or dict(kind='text', text=text[:60000], truncated=len(text) > 60000)


def attachment_packet(attachment):
    """Only bounded, explicitly located attachment data goes to the model."""
    p = attachment['preview']
    out = {k: attachment[k] for k in ('id', 'name', 'role', 'sample_state', 'sha256')}
    if p['kind'] == 'table':
        out['data'] = {k: p[k] for k in ('kind', 'total_rows', 'columns', 'header', 'column_ranges', 'note')}
        out['data']['first_preview_rows'] = [dict(line=n, values=r) for n, r in zip(p['line_numbers'][:24], p['rows'][:24])]
    elif p['kind'] == 'structure':
        out['data'] = dict(kind='structure', formula=p['formula'], atoms=len(p['atoms']), note=p['note'])
        if attachment.get('candidate_model'):
            out['data']['candidate_model'] = attachment['candidate_model']
    elif p['kind'] == 'pdf':
        out['data'] = dict(kind='pdf', page_count=p['page_count'], text_pages=p['text_pages'][:16], note=p['note'])
    elif p['kind'] == 'spreadsheet':
        out['data'] = dict(kind='spreadsheet', sheets=[dict(s, rows=s['rows'][:50]) for s in p['sheets']], note=p['note'])
    else:
        out['data'] = p
    return out
