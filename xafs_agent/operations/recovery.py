"""Explicit retry of execution failures with immutable prior result receipts."""
import json
from pathlib import Path

from .common import atomic_json, digest


def execution_failed(result):
    return any(v.get('state') in {'failed', 'partial', 'degraded'} for v in result.stage_status.values()) \
        or result.review_status == 'incomplete'


def prepare(session, result_path, retry_failed):
    """Return a reusable result, or select a fresh/resumed recovery thread."""
    from ..types import AnalysisResult
    receipt_path = session.directory / 'result_receipt.json'
    active_path = session.directory / 'recovery_active.json'
    active = json.loads(active_path.read_text(encoding='utf-8')) if active_path.exists() else None
    if active and active.get('experiment_fingerprint') != session.manifest['fingerprint']:
        raise ValueError('Recovery experiment binding changed')
    result = None
    if result_path.exists() and receipt_path.exists():
        receipt = json.loads(receipt_path.read_text(encoding='utf-8'))
        if digest(result_path) != receipt['sha256']:
            raise ValueError('Result checksum mismatch')
        result = AnalysisResult.model_validate_json(result_path.read_text(encoding='utf-8'))
    if active and active['state'] in {'running', 'interrupted'}:
        if result is None or digest(result_path) != active['prior_result_sha256']:
            # A committed result can precede the final active-marker update.
            if result and result.runtime_metrics.get('recovery_epoch') == active['epoch']:
                active.update(state='completed', result_sha256=digest(result_path))
                atomic_json(active_path, active)
            else:
                raise ValueError('Recovery prior-result binding changed')
        else:
            session.recovery_epoch = active['epoch']
            session.checkpoint_thread = active['checkpoint_thread']
            session.event('recovery_resumed', epoch=active['epoch'])
            return None
    if result is None:
        return None
    if not retry_failed or not execution_failed(result):
        session.event('result_reused')
        return result
    epoch = (active['epoch'] if active else 0) + 1
    history = session.directory / 'recovery' / ('attempt_' + str(epoch).zfill(4))
    history.mkdir(parents=True, exist_ok=False)
    (history / 'result_before.json').write_bytes(result_path.read_bytes())
    (history / 'receipt_before.json').write_bytes(receipt_path.read_bytes())
    session.recovery_epoch = epoch
    session.checkpoint_thread = session.run_id + '_recovery_' + str(epoch)
    atomic_json(active_path, dict(state='running', epoch=epoch,
        checkpoint_thread=session.checkpoint_thread, prior_result_sha256=digest(result_path),
        experiment_fingerprint=session.manifest['fingerprint']))
    session.event('recovery_started', epoch=epoch, prior_result_sha256=digest(result_path))
    return None


def finish(session, result_path):
    if not session.recovery_epoch:
        return
    path = session.directory / 'recovery_active.json'
    active = json.loads(path.read_text(encoding='utf-8'))
    history = session.directory / 'recovery' / ('attempt_' + str(session.recovery_epoch).zfill(4))
    (history / 'result_after.json').write_bytes(result_path.read_bytes())
    active.update(state='completed', result_sha256=digest(result_path))
    atomic_json(path, active)
    session.event('recovery_completed', epoch=session.recovery_epoch, result_sha256=digest(result_path))


def interrupted(session, error):
    if session.recovery_epoch:
        path = session.directory / 'recovery_active.json'
        active = json.loads(path.read_text(encoding='utf-8'))
        active.update(state='interrupted', error_type=type(error).__name__)
        atomic_json(path, active)
