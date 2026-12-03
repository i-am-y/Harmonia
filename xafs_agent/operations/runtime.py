"""Per-run SQLite checkpoints and a durable operation journal.

The OS lock is the authority for a live run, not an expiring lease. A crashed
process releases it automatically; a second caller cannot steal an active run.
"""
from contextvars import ContextVar
from contextlib import contextmanager, ExitStack
from functools import wraps
import inspect
import json
from pathlib import Path
import re
import sqlite3
import time
import threading
from uuid import uuid4
from .common import atomic_json, digest, file_lock, fingerprint
from .provenance import experiment_manifest
from .results import summarize_result

CURRENT_RUN = ContextVar('research_run', default=None)

@contextmanager
def run_lock(root, run_id):
    with ExitStack() as stack:
        with file_lock(root/'catalog.lock',blocking=True):
            stack.enter_context(file_lock(root/'locks'/(run_id+'.lock')))
        yield


class RunSession:
    def __init__(self, directory, run_id, manifest, resume=False):
        self.directory = Path(directory) / 'runs' / run_id
        self.directory.mkdir(parents=True, exist_ok=True)
        self.run_id = run_id
        self.manifest = manifest
        self.resume = resume
        self.recovery_epoch = 0
        self.checkpoint_thread = run_id
        self._operation_locks = {}
        self._operation_guard = threading.Lock()
        self.database = self.directory / 'journal.sqlite3'
        with self.connect() as db:
            db.executescript('''
                CREATE TABLE IF NOT EXISTS events(id INTEGER PRIMARY KEY, at REAL, kind TEXT, payload TEXT);
                CREATE TABLE IF NOT EXISTS operations(key TEXT PRIMARY KEY, kind TEXT, payload TEXT, sha256 TEXT);
                CREATE TABLE IF NOT EXISTS fits(id TEXT PRIMARY KEY, payload TEXT);
                CREATE TABLE IF NOT EXISTS artifacts(path TEXT PRIMARY KEY, sha256 TEXT);
            ''')

    @contextmanager
    def connect(self):
        connection=sqlite3.connect(self.database, timeout=30)
        try:
            with connection:
                yield connection
        finally:
            connection.close()

    def event(self, kind, **payload):
        with self.connect() as db:
            db.execute('INSERT INTO events(at,kind,payload) VALUES(?,?,?)',
                       (time.time(), kind, json.dumps(payload, ensure_ascii=False, allow_nan=False)))

    def resolve_skill(self, event, **context):
        """Persist a capability resolution without implying LLM prompt injection."""
        from ..capabilities.skills import resolve_event
        receipt = resolve_event(event, context=context)
        with self.operation_lock('skill_resolutions'):
            path = self.directory / 'skill_resolutions.json'
            records = json.loads(path.read_text(encoding='utf-8')) if path.exists() else []
            records.append(receipt)
            atomic_json(path, records)
        self.event('skill_resolved', **receipt)
        return receipt

    @contextmanager
    def operation_lock(self, key):
        with self._operation_guard:
            lock=self._operation_locks.setdefault(key,threading.Lock())
        with lock: yield

    def get(self, key):
        with self.connect() as db:
            row = db.execute('SELECT payload,sha256 FROM operations WHERE key=?', (key,)).fetchone()
        if row is None: return None
        value = json.loads(row[0])
        if fingerprint(value) != row[1]: raise ValueError('Operation journal checksum mismatch')
        return value

    def put(self, key, kind, value):
        with self.connect() as db:
            db.execute('INSERT INTO operations VALUES(?,?,?,?)',
                       (key, kind, json.dumps(value, ensure_ascii=False, allow_nan=False), fingerprint(value)))

    def remember_fit(self, fit_id, fit):
        with self.connect() as db:
            db.execute('INSERT OR REPLACE INTO fits VALUES(?,?)',
                       (fit_id, json.dumps(fit, ensure_ascii=False, allow_nan=False)))

    def record_artifacts(self, fit):
        directory=fit.get('artifact_dir')
        if not directory: return
        with self.connect() as db:
            for path in Path(directory).rglob('*'):
                if path.is_file():
                    db.execute('INSERT OR IGNORE INTO artifacts VALUES(?,?)',(str(path.resolve()),digest(path)))

    def verify_artifacts(self):
        with self.connect() as db:
            records=db.execute('SELECT path,sha256 FROM artifacts').fetchall()
        for path,expected in records:
            if not Path(path).is_file() or digest(path)!=expected:
                raise ValueError('Persisted artifact missing or modified: '+path)

    def recall_fit(self, fit_id):
        with self.connect() as db:
            row = db.execute('SELECT payload FROM fits WHERE id=?', (fit_id,)).fetchone()
        return json.loads(row[0]) if row else None

    def metrics(self):
        with self.connect() as db:
            events = [(kind, json.loads(payload)) for kind,payload in db.execute('SELECT kind,payload FROM events ORDER BY id')]
        llm = [v for k,v in events if k == 'llm_finished']
        return dict(event_count=len(events), llm_requests=len(llm),
                    recovery_epoch=self.recovery_epoch,
                    llm_seconds=sum(v.get('seconds',0) for v in llm),
                    input_tokens=sum((v.get('usage') or {}).get('input_tokens',0) for v in llm),
                    output_tokens=sum((v.get('usage') or {}).get('output_tokens',0) for v in llm),
                    requests_without_usage=sum(not v.get('usage') for v in llm),
                    cost=None, cost_reason='No verified pricing configured',
                    stages=[v for k,v in events if k == 'stage_finished'],
                    tools=[v for k,v in events if k == 'tool_finished'],
                    cached_operations=sum(k == 'operation_reused' for k,v in events))


def tracked_stage(name, function):
    def invoke(state):
        session = CURRENT_RUN.get()
        start = time.perf_counter()
        if session:
            session.event('stage_started', stage=name)
            if name == 'EXAFS Fitting Agent':
                session.resolve_skill('l1_fit_planning', stage=name)
            elif name == 'Interpretation Expert':
                session.resolve_skill('runtime_retrieval', stage=name)
        try:
            if session and session.manifest.get('fingerprint'):
                from .stage_cache import execute_stage
                out, cached = execute_stage(session, name, function, state)
            else:
                out, cached = function(state), False
        except BaseException as exc:
            if session: session.event('stage_interrupted', stage=name, error_type=type(exc).__name__)
            raise
        if session:
            if name == 'EXAFS Fitting Agent':
                session.resolve_skill('l1_fit_audit', stage=name,
                                      verdict=out.get('fit_verdict'))
            session.event('stage_finished', stage=name, seconds=time.perf_counter()-start,
                          statuses=out.get('stage_status', {}), cached=cached)
        return out
    return invoke


def invoke_graph(graph, initial, config):
    session = CURRENT_RUN.get()
    if not session: return graph.invoke(initial, config=config)
    cfg = dict(config, configurable={'thread_id':session.checkpoint_thread})
    checkpoint = graph.get_state(cfg)
    if checkpoint.values:
        if not checkpoint.next: return checkpoint.values
        return graph.invoke(None, config=cfg, durability='sync')
    return graph.invoke(initial, config=cfg, durability='sync')


def durable_analysis(function):
    signature = inspect.signature(function)
    @wraps(function)
    def invoke(self, *args, **kwargs):
        task_id = kwargs.pop('task_id', None)
        resume = kwargs.pop('resume', False)
        retry_failed = kwargs.pop('retry_failed', False)
        if retry_failed and not resume:
            raise ValueError('retry_failed requires resume=True and an existing immutable experiment')
        if not self.config.durable_runs and not task_id:
            result = function(self, *args, **kwargs)
            result.result_contract = summarize_result(result)
            return result
        bound = signature.bind(self, *args, **kwargs)
        bound.apply_defaults()
        arguments = {k:v for k,v in bound.arguments.items() if k != 'self'}
        run_id = task_id or uuid4().hex
        if not re.fullmatch(r'[A-Za-z0-9_-]{1,80}', run_id):
            raise ValueError('task_id must contain only 1-80 letters, digits, _ or -')
        if not self._analysis_lock.acquire(blocking=False):
            raise RuntimeError('One engine instance may run only one analysis at a time')
        connection = None
        token = None
        try:
            from .storage import StoragePaths
            root = StoragePaths.from_config(self.config).runtime
            with run_lock(root, run_id), ExitStack() as resources:
                # Freeze the searchable corpus in this engine before fingerprinting.
                if self.kb is not None: resources.enter_context(self.kb.pin())
                knowledge = self.kb.snapshot() if self.kb is not None else None
                manifest = experiment_manifest(self.config, arguments, knowledge)
                session = RunSession(root, run_id, manifest, resume)
                if (session.directory/'invalidated.json').exists():
                    raise ValueError('Task invalidated by an input change; start a new task')
                manifest_path = session.directory / 'experiment.json'
                if manifest_path.exists():
                    if not resume: raise FileExistsError('Task exists; use resume=True or a new task_id')
                    old = json.loads(manifest_path.read_text(encoding='utf-8'))
                    if old['fingerprint'] != manifest['fingerprint']:
                        raise ValueError('Resume refused: input, configuration, source, environment or knowledge changed')
                else:
                    if resume: raise FileNotFoundError('No existing task to resume')
                    atomic_json(manifest_path, manifest)
                from .provenance import archive_inputs_and_code
                archive_inputs_and_code(manifest, session.directory, root)
                session.verify_artifacts()
                result_path = session.directory / 'result.json'
                from .recovery import prepare, finish, interrupted
                existing = prepare(session, result_path, retry_failed)
                if existing is not None:
                    return existing
                token = CURRENT_RUN.set(session)
                from langgraph.checkpoint.sqlite import SqliteSaver
                connection = sqlite3.connect(session.directory / 'checkpoints.sqlite3', check_same_thread=False, timeout=30)
                self._checkpointer = SqliteSaver(connection)
                self._graph = None
                session.event('run_started', resumed=resume)
                session.resolve_skill('input_preflight', source='durable_analysis')
                atomic_json(session.directory / 'status.json', dict(state='running',run_id=run_id))
                try:
                    result = function(self, *args, **kwargs)
                    for source, expected in manifest['inputs'].items():
                        if digest(source) != expected:
                            atomic_json(session.directory/'invalidated.json',dict(reason='input_changed',source=source))
                            raise ValueError('Input changed during analysis; start a new task')
                    result.result_contract = summarize_result(result)
                    result.experiment_manifest = manifest
                    result.runtime_metrics = session.metrics()
                    atomic_json(result_path, result.model_dump(mode='json'))
                    atomic_json(session.directory / 'result_receipt.json', {'sha256':digest(result_path)})
                    finish(session, result_path)
                    atomic_json(session.directory / 'status.json', dict(state='completed',run_id=run_id,
                                result_status=result.status, **{k:result.result_contract[k] for k in ('execution_status','scientific_status')}))
                    session.event('run_completed', result_status=result.status)
                    return result
                except BaseException as exc:
                    interrupted(session, exc)
                    atomic_json(session.directory / 'status.json', dict(state='interrupted',run_id=run_id,error_type=type(exc).__name__))
                    session.event('run_interrupted', error_type=type(exc).__name__)
                    raise
        finally:
            if token is not None: CURRENT_RUN.reset(token)
            self._checkpointer = None
            self._graph = None
            if connection is not None: connection.close()
            self._analysis_lock.release()
    return invoke
