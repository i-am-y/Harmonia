from __future__ import annotations

import hashlib
import json
import os
from pathlib import Path
import re
import threading
import time
import uuid

PROJECT = Path(__file__).resolve().parents[2]
ROOT = Path(os.environ.get('XAFS_WORKBENCH_DATA', PROJECT / '.xafs_workbench')).resolve()
WEB = Path(__file__).parent / 'web'
LOCK = threading.RLock()


def uid(prefix):
    return prefix + '_' + uuid.uuid4().hex[:16]


def sha(path):
    h = hashlib.sha256()
    with Path(path).open('rb') as stream:
        for block in iter(lambda: stream.read(4 * 1024 * 1024), b''):
            h.update(block)
    return h.hexdigest()


def read(path):
    return json.loads(Path(path).read_text(encoding='utf-8'))


def write(path, obj):
    path = Path(path)
    with LOCK:
        path.parent.mkdir(parents=True, exist_ok=True)
        temp = path.with_name(path.name + '.' + uuid.uuid4().hex + '.tmp')
        temp.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False), encoding='utf-8')
        temp.replace(path)


def entity(kind, identifier):
    if kind not in {'samples', 'runs'} or not re.fullmatch(r'[a-z]+_[a-f0-9]{16}', identifier):
        raise ValueError('无效的记录编号')
    folder = ROOT / kind / identifier
    if not (folder / 'record.json').is_file():
        raise FileNotFoundError('记录不存在')
    return folder


def update(folder, **values):
    with LOCK:
        record = read(folder / 'record.json')
        record.update(values)
        write(folder / 'record.json', record)
        return record


def event(folder, stage, state, message, **values):
    with LOCK:
        record = read(folder / 'record.json')
        record.setdefault('events', []).append(dict(sequence=len(record.get('events', [])) + 1,
            at=time.time(), stage=stage, state=state, message=message, **values))
        record['stage'] = stage
        write(folder / 'record.json', record)


def safe_name(name):
    name = re.split(r'[/\\]', name or 'attachment')[-1]
    return re.sub(r'[^\w.\-\u4e00-\u9fff ()]', '_', name)[:160] or 'attachment'
