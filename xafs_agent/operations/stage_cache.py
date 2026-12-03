"""Hash-bound successful node reuse within one immutable experiment."""
from contextvars import ContextVar

from langchain_core.messages import BaseMessage, message_to_dict, messages_from_dict

from .common import fingerprint

CURRENT_STAGE_SCOPE = ContextVar('xafs_stage_operation_scope', default=None)
COMMON = ('sample_id', 'domain', 'material_context', 'experiment_context', 'user_questions',
          'requested_quantities', 'task_contract', 'exafs_fit_data', 'fit_verdict',
          'exafs_report', 'kb_evidence', 'kb_evidence_archive')


def encode(value):
    if isinstance(value, BaseMessage):
        from .model import visible_message
        payload = message_to_dict(visible_message(value))
        payload['data'].pop('id', None)
        return {'__xafs_public_message__': payload}
    if isinstance(value, dict):
        return {key: encode(item) for key, item in value.items()}
    if isinstance(value, (list, tuple)):
        return [encode(item) for item in value]
    return value


def decode(value):
    if isinstance(value, dict):
        if set(value) == {'__xafs_public_message__'}:
            return messages_from_dict([value['__xafs_public_message__']])[0]
        return {key: decode(item) for key, item in value.items()}
    if isinstance(value, list):
        return [decode(item) for item in value]
    return value


def input_binding(name, state, manifest):
    if name == 'EXAFS Fitting Agent':
        selected = state
    else:
        keys = [*COMMON, 'interpretation_report']
        if name.startswith('Mechanism ') or name == 'Targeted Evidence':
            keys += ['debate_state', 'supplemental_cards']
        elif name in {'SP-Correlator', 'Material Optimizer', 'UQ', 'PI'}:
            keys += ['debate_state', 'final_mechanism', 'review_status']
        if name == 'PI':
            keys += ['sp_report', 'optimizer_report', 'uq_report', 'stage_status']
        selected = {key: state.get(key) for key in keys}
    return fingerprint(dict(stage=name, experiment=manifest['fingerprint'], inputs=encode(selected)))


def reusable(out):
    statuses = out.get('stage_status') or {}
    return bool(statuses) and not any(v.get('state') in {'failed', 'partial', 'degraded'} for v in statuses.values()) \
        and out.get('review_status') != 'incomplete'


def execute_stage(session, name, function, state):
    binding = input_binding(name, state, session.manifest)
    key = 'stage:' + binding
    with session.operation_lock(key):
        cached = session.get(key)
        if cached is not None:
            if cached['input_sha256'] != binding or cached['output_sha256'] != fingerprint(cached['output']):
                raise ValueError('Stage cache binding mismatch')
            out = decode(cached['output'])
            if not reusable(out):
                raise ValueError('A failed node cannot be reused as a successful stage')
            session.event('operation_reused', kind_of_operation='stage', stage=name,
                          input_sha256=binding, output_sha256=cached['output_sha256'])
            return out, True
        token = CURRENT_STAGE_SCOPE.set(dict(stage=name, input_sha256=binding, recovery_epoch=session.recovery_epoch))
        try:
            out = function(state)
        finally:
            CURRENT_STAGE_SCOPE.reset(token)
        payload = encode(out)
        if reusable(out):
            session.put(key, 'stage', dict(input_sha256=binding, output_sha256=fingerprint(payload),
                                         output=payload, created_recovery_epoch=session.recovery_epoch))
        return out, False
