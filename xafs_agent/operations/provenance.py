"""Content-bound experiment identity, without credentials or provider reasoning."""
from dataclasses import asdict
from pathlib import Path
import importlib.metadata
import subprocess
import sys
import json
import shutil
from urllib.parse import urlsplit, urlunsplit
from .common import digest, fingerprint


def safe_config(config):
    data = asdict(config)
    for key in ('base_url', 'l1_base_url'):
        if data.get(key):
            u = urlsplit(data[key])
            data[key] = urlunsplit((u.scheme, u.netloc.split('@')[-1], u.path, '', ''))
    return json.loads(json.dumps(data))


def code_manifest():
    root = Path(__file__).resolve().parents[2]
    tracked = list((root / 'xafs_agent').rglob('*.py'))
    tracked += list((root / 'mcp_servers').rglob('*.py'))
    tracked += list((root / 'xafs_agent/science').glob('calibration_registry.json'))
    harness = root / 'training/agent_task_harness_v1.py'
    if harness.is_file(): tracked.append(harness)
    skill_root = root / 'skills'
    if skill_root.is_dir():
        tracked += [p for p in skill_root.rglob('*') if p.is_file() and p.suffix in {'.md', '.yaml', '.json'}]
    files = {str(p.relative_to(root)).replace('\\','/'): digest(p)
             for p in sorted(set(tracked))}
    for p in (root / 'pyproject.toml',):
        if p.is_file(): files[p.name] = digest(p)
    try:
        head = subprocess.run(['git','rev-parse','HEAD'], cwd=root, capture_output=True,
                              text=True, timeout=10, check=True).stdout.strip()
    except (OSError, subprocess.SubprocessError):
        head = None
    versions = {}
    for package in ('langgraph','langgraph-checkpoint','langgraph-checkpoint-sqlite',
                    'langchain-core','langchain-openai','numpy','scipy','lmfit','xraylarch','chromadb','mcp'):
        try: versions[package] = importlib.metadata.version(package)
        except importlib.metadata.PackageNotFoundError: versions[package] = None
    return dict(git_head=head, working_source_sha256=files,
                python=sys.version, dependencies=versions)


def input_files(arguments):
    files = {}
    def walk(value):
        if isinstance(value, dict):
            for key, v in value.items():
                if isinstance(v, str) and (key.endswith('_path') or key.endswith('_file')) and v:
                    p = Path(v).expanduser().resolve()
                    if not p.is_file(): raise FileNotFoundError(p)
                    files[str(p)] = digest(p)
                elif isinstance(v, (dict, list, tuple)): walk(v)
        elif isinstance(value, (list, tuple)):
            for v in value: walk(v)
    walk(arguments)
    return files


def experiment_manifest(config, arguments, knowledge=None):
    # The in-memory identity must use the same JSON representation as durable
    # storage. Tuple defaults (e.g. requested_quantities) otherwise change on
    # reload, despite describing an identical task and fingerprint.
    arguments = json.loads(json.dumps(arguments, ensure_ascii=False, allow_nan=False))
    data = dict(version='experiment-1', arguments=arguments, inputs=input_files(dict(arguments=arguments, scientific_options=config.scientific_options)),
                config=safe_config(config), code=code_manifest(), knowledge=knowledge)
    # Runtime storage and concurrency changes do not silently reuse a previous run either.
    data['fingerprint'] = fingerprint(data)
    return data


def archive_inputs_and_code(manifest, run_directory, runtime_root):
    """Keep the exact inputs and uncommitted source, not just hashes of lost files."""
    from .common import atomic_json, file_lock
    mapping={}
    for source, expected in manifest['inputs'].items():
        target=Path(run_directory)/'inputs'/expected/Path(source).name
        target.parent.mkdir(parents=True,exist_ok=True)
        if not target.exists(): shutil.copy2(source,target)
        if digest(target)!=expected:raise ValueError('Input changed while archiving')
        mapping[source]=str(target.relative_to(run_directory))
    atomic_json(Path(run_directory)/'input_archive.json',mapping)
    files=manifest['code']['working_source_sha256']
    revision=fingerprint(files)
    destination=Path(runtime_root)/'sources'/revision
    project=Path(__file__).resolve().parents[2]
    with file_lock(Path(runtime_root)/'source-locks'/(revision+'.lock'),blocking=True):
        for name,expected in files.items():
            target=destination/name;target.parent.mkdir(parents=True,exist_ok=True)
            if not target.exists():shutil.copy2(project/name,target)
            if digest(target)!=expected:raise ValueError('Source changed while archiving')
        atomic_json(destination/'source_manifest.json',files)
    atomic_json(Path(run_directory)/'source_archive.json',dict(revision=revision,path=str(destination)))
