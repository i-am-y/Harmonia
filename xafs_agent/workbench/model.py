"""Project DeepSeek only; visible request/response/timing receipts stay on the server."""
from __future__ import annotations

import base64
import json
from pathlib import Path

from langchain_core.messages import HumanMessage, SystemMessage

from ..config import XafsConfig
from ..graph.runtime import invoke_checked
from ..kb.audited_deepseek import AuditedDeepSeek, STAGE
from .common import PROJECT
from .common import write


def configuration():
    from dotenv import load_dotenv
    load_dotenv(PROJECT / '.env', override=False)
    cfg = XafsConfig.from_env()
    if cfg.model != 'deepseek-v4-flash':
        raise ValueError('工作台使用项目明确配置的deepseek-v4-flash')
    cfg.timeout_seconds = 180
    cfg.thinking_mode = 'disabled'
    cfg.max_output_tokens = 12000
    return cfg


def client(folder):
    return AuditedDeepSeek(configuration(), Path(folder) / 'calls')


def image_part(path):
    from PIL import Image
    import io
    with Image.open(path) as image:
        image = image.convert('RGB')
        image.thumbnail((2200, 2200))
        buf = io.BytesIO()
        image.save(buf, format='JPEG', quality=92)
    return {'type': 'image_url', 'image_url': {'url': 'data:image/jpeg;base64,' +
            base64.b64encode(buf.getvalue()).decode(), 'detail': 'high'}}


def structured(folder, stage, system, packet, schema, check=None, images=()):
    content = [{'type': 'text', 'text': json.dumps(packet, ensure_ascii=False, allow_nan=False)}]
    for label, image in images:
        content.append({'type': 'text', 'text': label})
        content.append(image)
    token = STAGE.set(stage)
    try:
        value, status = invoke_checked(client(folder), [SystemMessage(content=system + '\nJSON schema:\n' +
            json.dumps(schema.model_json_schema(), ensure_ascii=False)), HumanMessage(content=content)],
            retries=2 if stage == 'l3_challenger' else 1, schema=schema, check=check)
    finally:
        STAGE.reset(token)
    write(Path(folder)/'structured_status.json',dict(stage=stage,status=status,valid=value is not None))
    if value is None:
        raise RuntimeError(stage + '未返回通过校验的结果；失败响应已留存，可重试')
    return value.model_dump(), status
