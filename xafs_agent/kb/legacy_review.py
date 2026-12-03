"""Hash-bound replacement of legacy Markdown at stable citation paths.

Evidence is staged under a hidden directory. The registry is committed before
the Markdown replacement, so interruption fails closed rather than indexing
the old unchecked text as newly reviewed. Backups are mandatory and immutable.
"""
from pathlib import Path
import json
import os
import shutil
import uuid

from .structured import inside, sha, read, write, markdown, validate
from .ingestion import _atomic_write

DIRECTORY='.kb_reviews'


def registry(root):
    path=Path(root)/DIRECTORY/'registry.json'
    if not path.exists():return {}
    data=read(path)
    if not isinstance(data,dict) or data.get('version')!=1 or not isinstance(data.get('documents'),dict):
        raise ValueError('Invalid legacy-review registry')
    return data['documents']


def rendered(package, md_path):
    prefix=os.path.relpath(package,Path(md_path).parent).replace('\\','/')
    return markdown(package).replace('](.evidence/', ']('+prefix+'/')


def verify(root, source, entry):
    root=Path(root).resolve()
    md=inside(root,source)
    package=inside(root,entry['package'])
    if not package.is_relative_to((root/DIRECTORY/'packages').resolve()):
        raise ValueError('Legacy evidence outside review package directory')
    if sha(md)!=entry['text_sha256'] or sha(package/'seal.json')!=entry['seal_sha256']:
        raise ValueError('Reviewed legacy text or evidence seal changed')
    seal=read(package/'seal.json')
    for path,digest in seal['files'].items():
        if sha(inside(package,path))!=digest:
            raise ValueError('Legacy evidence changed: '+path)
    if md.read_bytes()!=rendered(package,md).encode('utf-8'):
        raise ValueError('Legacy Markdown differs from approved evidence')


def replace_legacy(package, root, source, expected_old_sha256, backup):
    package,root,backup=Path(package).resolve(),Path(root).resolve(),Path(backup).resolve()
    validate(package)
    md=inside(root,source)
    entries=registry(root)
    if source in entries:raise ValueError('Already migrated; create an explicit new review version')
    if not md.is_file() or sha(md)!=expected_old_sha256:
        raise ValueError('Legacy source changed since review began')
    # The backup must remain outside the searchable corpus.
    if backup.is_relative_to(root):raise ValueError('Backup must be outside knowledge base')
    old=inside(backup,source)
    if old.exists():
        if sha(old)!=expected_old_sha256:raise ValueError('Backup mismatch; refusing overwrite')
    else:
        old.parent.mkdir(parents=True,exist_ok=True);shutil.copy2(md,old)
    container=root/DIRECTORY/'packages';container.mkdir(parents=True,exist_ok=True)
    dest=container/(md.stem+'_'+uuid.uuid4().hex[:12])
    shutil.copytree(package,dest)
    seal={'files':{p.relative_to(dest).as_posix():sha(p) for p in dest.rglob('*') if p.is_file()}}
    write(dest/'seal.json',seal)
    text=rendered(dest,md)
    import hashlib
    entry=dict(package=dest.relative_to(root).as_posix(),old_sha256=expected_old_sha256,
        text_sha256=hashlib.sha256(text.encode('utf-8')).hexdigest(),seal_sha256=sha(dest/'seal.json'))
    entries[source]=entry
    _atomic_write(root/DIRECTORY/'registry.json',json.dumps(dict(version=1,documents=entries),ensure_ascii=False,indent=2))
    _atomic_write(md,text)
    verify(root,source,entry)
    return entry
