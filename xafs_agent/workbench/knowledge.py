"""Reuse an explicitly verified retrieval snapshot, rechecking text/review identities.

This cache is a text retrieval snapshot, not a fresh bulk re-audit of every parser
image/API receipt. Selected PDF/normalized/review contents are separately SHA-bound
by sources.py before they can be shown as page evidence.
"""
from __future__ import annotations

import os
from pathlib import Path

from .common import ROOT, read, write, sha


def identities(root):
    paths=[]
    for directory,dirs,files in os.walk(root):
        dirs[:]=[d for d in dirs if not d.startswith('.')]
        paths.extend(Path(directory)/f for f in files if Path(f).suffix.lower() in {'.md','.pdf'})
    for path in list(paths):
        if path.suffix.lower()=='.md':
            evidence=path.parent/'.evidence'
            paths.extend(evidence/name for name in ['publication.json','normalized.json','review.json'] if (evidence/name).exists())
    registry=root/'.kb_reviews/registry.json'
    if registry.exists():
        paths.append(registry)
        for entry in read(registry).get('documents',{}).values():
            package=(root/entry['package']).resolve()
            if not package.is_relative_to((root/'.kb_reviews/packages').resolve()):
                raise ValueError('历史审核包路径越出知识库')
            paths.extend(package/name for name in ['seal.json','normalized.json','review.json'] if (package/name).exists())
    return {str(p.relative_to(root)):sha(p) for p in sorted(set(paths))}


def save_snapshot(snapshot,kb,index,provenance):
    for receipt in snapshot['receipts']:
        if receipt.get('state')=='ready' and sha(kb/receipt['source'])!=receipt['source_sha256']:
            raise ValueError('已验证检索快照与当前来源文字不一致')
    folder=ROOT/'cache'
    write(folder/'retrieval_snapshot.json',snapshot)
    write(folder/'retrieval_snapshot_receipt.json',dict(snapshot_sha256=sha(folder/'retrieval_snapshot.json'),
        knowledge_revision=snapshot['revision'],kb_path=str(kb.resolve()),index_path=str(index),
        identities=identities(kb),provenance=provenance,
        scope='冻结检索文字、解析算法及入库清单身份；命中来源的原PDF另行逐项核对，不宣称每次重审全部解析图片和API回执。'))


def build(cfg):
    from ..kb.retriever import KnowledgeRetriever
    from ..kb.bm25 import BM25Index
    kb,_shared_index=cfg.resolved_kb_paths();kb=Path(kb)
    # Product runs own their derived vector cache. Other scientific runtimes
    # must not update or repair the same persistent Chroma index concurrently.
    index=Path(os.environ.get('XAFS_WORKBENCH_INDEX',ROOT/'cache/vector_index_v1')).expanduser().resolve()
    base=KnowledgeRetriever(str(kb),index_dir=index,embedder_name=cfg.kb_embedder)
    folder=ROOT/'cache'; mode='full_ingestion_verification'
    if (folder/'retrieval_snapshot_receipt.json').exists():
        receipt=read(folder/'retrieval_snapshot_receipt.json')
        snapshot=read(folder/'retrieval_snapshot.json')
        algorithms={name:sha(Path(__file__).parents[1]/'kb'/name) for name in snapshot['algorithms']}
        if (receipt['snapshot_sha256']==sha(folder/'retrieval_snapshot.json') and receipt['kb_path']==str(kb.resolve())
            and identities(kb)==receipt['identities'] and algorithms==snapshot['algorithms']):
            base._chunks=snapshot['chunks'];base._parents=snapshot['parents'];base.ingestion_report=snapshot['receipts']
            base._bm25=BM25Index(base._chunks);base._chunks_ready=True
            base.vector_min_similarity=snapshot['vector_min_similarity'];mode='verified_text_snapshot'
    base._ensure_ready()
    if not base._chroma_ready or base._embedder is None:
        raise RuntimeError('BM25与向量后端没有同时就绪')
    if mode=='full_ingestion_verification':
        save_snapshot(base.snapshot(),kb,index,dict(method='existing KnowledgeRetriever full ingestion verification'))
    base.workbench_validation_mode=mode
    return base
