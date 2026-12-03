"""FEFF file adapter without LLM/framework dependencies."""
from pathlib import Path
from .reader import read_xas_group

def resolve_data_path(path):
    return str(Path(path).expanduser().resolve())

def _load_feffpaths(work):
    from larch.xafs import feffpath
    paths = [(str(p), feffpath(str(p))) for p in sorted(Path(work).glob('feff*.dat'))]
    return sorted(paths, key=lambda item: item[1].reff)

def _backscatterer_of(path):
    return str(path.geom[1][0]) if path.geom and len(path.geom) >= 2 else '?'

def _nlegs(path):
    for name in ('nleg', 'nlegs'):
        if getattr(path, name, None):
            return int(getattr(path, name))
    return max(2, len(path.geom)-1) if path.geom else 2
