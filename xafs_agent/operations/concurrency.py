"""Shared local limits. Numerical jobs use bounded, killable worker processes."""
from contextlib import contextmanager
from dataclasses import asdict
import json
import math
import os
from pathlib import Path
import signal
import subprocess
import sys
import threading
import time
from uuid import uuid4
from .common import atomic_json, fingerprint
from .runtime import CURRENT_RUN


class ResourceController:
    def __init__(self, config):
        for value in (config.llm_concurrency, config.fit_processes, config.active_samples):
            if isinstance(value, bool) or not isinstance(value, int) or value < 1:
                raise ValueError('Concurrency limits must be positive integers')
        if config.llm_requests_per_minute < 0 or not math.isfinite(config.fit_timeout_seconds) or config.fit_timeout_seconds <= 0 or config.numerical_threads < 1 or config.max_retries < 0:
            raise ValueError('Invalid request rate or fit timeout')
        self.config = config
        self.llm_slots = threading.BoundedSemaphore(config.llm_concurrency)
        self.fit_slots = threading.BoundedSemaphore(config.fit_processes)
        self.rate_lock = threading.Lock()
        self.next_request = 0.0
        self.kb_lock = threading.RLock()

    @contextmanager
    def llm_slot(self):
        with self.llm_slots:
            # Conservative spacing, not a burst bucket. Zero means no explicit RPM cap.
            if self.config.llm_requests_per_minute:
                with self.rate_lock:
                    wait = max(0, self.next_request-time.monotonic())
                    if wait: time.sleep(wait)
                    self.next_request = time.monotonic()+60/self.config.llm_requests_per_minute
            yield

    def numerical(self, name, arguments, config):
        from ..tools.artifacts import _RUN_ID
        from ..science.reader import _READ_OPTIONS
        from ..tools.modeling import current_settings
        session = CURRENT_RUN.get()
        directory = ((session.directory if session else Path(config.runtime_dir).expanduser()) /
                     'workers' / uuid4().hex)
        directory.mkdir(parents=True)
        payload = dict(tool=name, arguments=arguments, config=asdict(config),
                       run_id=_RUN_ID.get(), read_options=_READ_OPTIONS.get(),
                       model_settings=asdict(current_settings()))
        atomic_json(directory/'request.json', payload)
        env = dict(os.environ)
        for key in ('OMP_NUM_THREADS','OPENBLAS_NUM_THREADS','MKL_NUM_THREADS','NUMEXPR_NUM_THREADS'):
            env[key] = str(config.numerical_threads)
        project = Path(__file__).resolve().parents[2]
        env['PYTHONPATH'] = str(project) + os.pathsep + env.get('PYTHONPATH','')
        with self.fit_slots, (directory/'worker.log').open('wb') as log:
            proc = subprocess.Popen([sys.executable,'-m','xafs_agent.operations.worker',str(directory)],
                stdout=log,stderr=subprocess.STDOUT,env=env,cwd=project,
                creationflags=subprocess.CREATE_NO_WINDOW if os.name=='nt' else 0,
                start_new_session=os.name!='nt')
            try:
                proc.wait(timeout=config.fit_timeout_seconds)
            except BaseException:
                if os.name=='nt':
                    subprocess.run(['taskkill','/PID',str(proc.pid),'/T','/F'], capture_output=True,
                                   creationflags=subprocess.CREATE_NO_WINDOW)
                else:
                    os.killpg(proc.pid,signal.SIGKILL)
                proc.wait()
                raise
        if proc.returncode != 0:
            raise RuntimeError(f'Numerical worker failed ({proc.returncode}); log: {directory / "worker.log"}')
        result = json.loads((directory/'response.json').read_text(encoding='utf-8'))
        if result.get('exception'): raise RuntimeError(result['exception'])
        if result.get('fit'):
            restore_fit(result['fit'])
        return result['output']


def restore_fit(fit):
    from ..tools import exafs_validation
    fit_id = fit['fit_id']
    with exafs_validation._FIT_CACHE_LOCK:
        exafs_validation._FIT_CACHE[fit_id] = fit
        exafs_validation._FIT_CACHE.move_to_end(fit_id)
        while len(exafs_validation._FIT_CACHE)>exafs_validation._FIT_CACHE_MAX:
            exafs_validation._FIT_CACHE.popitem(last=False)
    session = CURRENT_RUN.get()
    if session:
        session.remember_fit(fit_id, fit)
        session.record_artifacts(fit)


def execute_tool(tool, arguments, call_id, config, controller):
    session = CURRENT_RUN.get()
    key = 'tool:' + fingerprint(dict(name=tool.name, arguments=arguments, call_id=call_id))
    cached = session.get(key) if session else None
    if cached is not None:
        if cached.get('fit'): restore_fit(cached['fit'])
        session.event('operation_reused', kind_of_operation='tool', tool=tool.name)
        return cached['output']
    start = time.perf_counter()
    numerical = tool.name in {'fit_exafs','list_exafs_paths','read_xas_edge'}
    try:
        output = (controller.numerical(tool.name, arguments, config)
                  if numerical and config.isolate_fits else tool.invoke(arguments))
    except Exception as exc:
        if session: session.event('tool_finished', tool=tool.name, seconds=time.perf_counter()-start,
                                  state='failed',error_type=type(exc).__name__)
        raise
    fit = None
    if tool.name == 'fit_exafs':
        from ..tools.exafs_validation import recall_fit
        body = json.loads(output) if isinstance(output,str) else output
        full = body.get('full_fit_file')
        fit = json.loads(Path(full).read_text(encoding='utf-8')) if full and Path(full).is_file() else recall_fit(body.get('fit_id',''))
        if fit and body.get('fit_id'):
            fit['fit_id'] = body['fit_id']
            restore_fit(fit)
    if session:
        session.put(key,'tool',dict(output=output,fit=fit))
        session.event('tool_finished',tool=tool.name,seconds=time.perf_counter()-start,state='returned')
    return output
