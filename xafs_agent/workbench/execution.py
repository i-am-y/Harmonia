"""Execute an accepted fit once, then run the bounded report debate."""
from __future__ import annotations

from dataclasses import replace
import copy
import shutil
import time

from .common import read, write, sha, entity, event, update


def prepare_reuse(sample, source_id, options):
    """Only a matching accepted native result may be reused; no client-supplied fit."""
    from ..graph.targeted import fingerprint
    from .pipeline import input_hash
    folder = entity('runs',source_id)
    source = read(folder/'record.json')
    snapshot = read(folder/'sample_snapshot.json')
    if source['sample_id'] != sample['id'] or source['status'] == 'running':
        raise ValueError('仅能复用同一样品的已结束运行')
    if source.get('input_hash') != input_hash(sample) or fingerprint(snapshot['summary']['summary']) != fingerprint(sample['summary']['summary']):
        raise ValueError('实验资料或确认摘要已变化，不能复用旧证据，请建立新的完整分析')
    if source.get('options') != options:
        raise ValueError('复用拟合时必须保留原拟合设置；改变窗口需建立新的完整分析')
    native = read(folder/'L1_result.json')
    fit = read(folder/'fit.json')
    if (source.get('fit_verdict') not in {'good','acceptable','caveat'} or
            native.get('fit_verdict') != source.get('fit_verdict') or
            native.get('stage_status',{}).get('L1',{}).get('state') != 'ok' or
            source.get('fit_id') != fit.get('fit_id') or
            (native.get('exafs_fit_data') or {}).get('fit_id') != fit.get('fit_id')):
        raise ValueError('原运行没有通过既有L1判据的规范拟合，不能复用')
    original = native['exafs_fit_data']
    if sha(original['full_fit_file']) != original['full_fit_sha256']:
        raise ValueError('原始完整拟合文件散列校验失败')
    for key,value in original.items():
        if key not in fit or fit[key] != value:
            raise ValueError('原运行的规范拟合与完整结果不一致：'+key)
    packet_file = folder/'L3/initial_packet.json'
    if not packet_file.exists(): packet_file = folder/'generation_packet.json'
    packet = read(packet_file) if packet_file.exists() else None
    if packet and packet['canonical_fit'].get('fit_id') != fit['fit_id']:
        raise ValueError('旧检索证据绑定了其他拟合')
    names = ['fit.json','L1_result.json']
    names += [name for name in ('remote_import_receipt.json','remote_result_bundle.zip')
              if (folder/name).is_file()]
    if packet and (folder/'retrieval.json').exists() and (folder/'evidence.json').exists():
        names += ['retrieval.json','evidence.json']
    return folder, dict(source_run_id=source_id,fit_id=fit['fit_id'],fit_verdict=source['fit_verdict'],
        source_files={name:sha(folder/name) for name in names},
        initial_packet_file=str(packet_file) if packet else None,
        initial_packet_sha256=sha(packet_file) if packet else None,
        initial_context_reusable='retrieval.json' in names,
        fit_source=copy.deepcopy(source.get('fit_source') or
            dict(kind='remote_import' if source.get('remote_fit_id') else 'local_L1',
                 remote_fit_id=source.get('remote_fit_id'),model=source.get('remote_model'))),
        new_fit_calls=0)


def copy_reuse(folder, source_folder, receipt):
    for name,digest in receipt['source_files'].items():
        if sha(source_folder/name) != digest:
            raise ValueError('创建新版本期间原运行产物发生变化')
        shutil.copy2(source_folder/name,folder/name)
    if receipt['initial_context_reusable']:
        packet = receipt['initial_packet_file']
        if sha(packet) != receipt['initial_packet_sha256']:
            raise ValueError('创建新版本期间原证据上下文发生变化')
        shutil.copy2(packet,folder/'reused_initial_packet.json')
    write(folder/'reuse_receipt.json',receipt)


def l1_run_configuration(folder, *, memory_mode=None, paper_profile=None):
    from .model import configuration
    base = configuration()
    if paper_profile:
        from ..science.bounded_fit import PROFILE
        science_options = dict(base.scientific_options, strict_fit_window=True,
            bounded_fit_profile=PROFILE if paper_profile.get('fit_constraints') == 'bounded' else None)
        if science_options['bounded_fit_profile']:
            science_options['max_nfev'] = 400
        base = replace(base, max_llm_rounds=12, max_fit_calls=3, max_tool_calls=30,
                       scientific_options=science_options, memory_dir=str(folder.parents[1] / 'memory'))
        memory_mode = paper_profile['l1_memory_mode']
    mode = memory_mode if memory_mode is not None else base.l1_memory_mode
    return replace(base, l1_only=True, kb_dir='', memory_enabled=False, memory_extract=False,
                   durable_runs=False, artifact_root=str(folder/'fit_artifacts'),
                   runtime_dir=str(folder/'engine_runtime'), l1_memory_mode=mode,
                   l1_memory_artifact_dir=str(folder/'L1/memory') if mode != 'baseline' else '')


def obtain_fit(folder, record, snapshot, context, cfg):
    from ..engine import XafsEngine
    from ..kb.audited_deepseek import AuditedDeepSeek, STAGE
    from .pipeline import l1_task_arguments
    if record.get('remote_fit_id'):
        fit = read(folder/'fit.json')
        if sha(fit['full_fit_file']) != fit['full_fit_sha256']:
            raise ValueError('导入后的原生拟合文件散列已变化')
        event(folder,'L1','complete','远端拟合已通过本地输入与科学校验，继续生成报告',
              fit_id=fit['fit_id'],model=record.get('remote_model'),new_local_L1_calls=0)
        return fit,0.0
    if record.get('reuse_run_id'):
        fit = read(folder/'fit.json')
        event(folder,'L1','complete','已校验并复用选定拟合，本轮不重新计算谱或拟合',fit_id=fit['fit_id'])
        return fit,0.0
    sample, options = snapshot['sample'],record['options']
    event(folder,'L1','running','正在读取完整谱数据、计算FEFF路径并执行L1拟合')
    started = time.perf_counter()
    engine = XafsEngine(cfg,model=AuditedDeepSeek(cfg,folder/'L1/calls'))
    fixed = {k:v for k,v in options.items() if k in {'model_id','kmin','kmax','rmin','rmax','kweight','rbkg'} and v is not None}
    selected = {role:next((a for a in snapshot['attachments'] if a['role']==role),None) for role in ('EXAFS','CIF')}
    token = STAGE.set('L1_fitting')
    try:
        result = engine.analyze(exafs_path=str(folder/selected['EXAFS']['file']),
            cif_path=str(folder/selected['CIF']['file']),absorber=sample['absorber'],edge=sample['edge'],
            sample_id=sample['name'],material_context=sample['composition']+'\n'+sample['treatment'],
            material_family=sample['composition'],
            experiment_context=context,user_questions=[sample['question']],energy_col=sample['energy_col'],
            mu_col=sample['mu_col'],mu_mode=sample['mu_mode'],data_kind=sample['data_kind'],
            energy_unit=sample['energy_unit'],axis_policy=sample.get('axis_policy','strict'),
            requested_quantities=['bond_length'],extra_fit_args=fixed,
            **l1_task_arguments(options, fixed_window=bool(record.get('paper_profile'))))
    finally:
        STAGE.reset(token)
    write(folder/'L1_result.json',result.model_dump(mode='json'))
    if result.l1_memory and cfg.l1_memory_mode == 'progressive':
        from ..memory.l1_review import propose_lessons
        propose_lessons(folder, result, cfg, sample['composition'])
    if not result.exafs_fit_data or result.fit_verdict not in {'good','acceptable','caveat'} or result.stage_status.get('L1',{}).get('state')!='ok':
        if options['compare_candidates'] and result.exafs_fit_data:
            raise RuntimeError('候选拟合已保留，但L1未返回通过比较契约的最终选择；当前版本不生成报告。请核查候选，不同窗口不能仅按R因子排名。')
        raise RuntimeError('L1未得到通过判据的拟合；实际尝试和失败原因已保留')
    fit = result.exafs_fit_data
    if sha(fit['full_fit_file']) != fit['full_fit_sha256']:
        raise ValueError('L1完整拟合文件散列不一致')
    full = read(fit['full_fit_file'])
    full.update(fit)
    write(folder/'fit.json',full)
    update(folder,fit_id=fit['fit_id'],fit_verdict=result.fit_verdict)
    event(folder,'L1','complete','L1拟合完成，可查看真实曲线和参数',fit_id=fit['fit_id'])
    return full,time.perf_counter()-started


def obtain_context(folder, record, fit, sample, context):
    from .pipeline import knowledge, retrieve
    from .sources import literature_source
    if record.get('reuse_run_id') and (folder/'reused_initial_packet.json').exists():
        started = time.perf_counter()
        base = knowledge()
        trace = read(folder/'retrieval.json')
        with base.pin():
            live = base.snapshot()
        if (live['revision'] == trace.get('knowledge_revision')
                and live.get('provider', 'xafs') == trace.get('provider', 'xafs')):
            packet = read(folder/'reused_initial_packet.json')
            old_ids = {e['id'] for e in packet['evidence']}
            cards = [c for c in read(folder/'evidence.json') if c['kind']=='literature' and c['id'] in old_ids]
            for card in cards:
                # Recheck retained source identity before reusing any old passage.
                literature_source.cache_clear()
                literature_source(card['source'],card['text'],card['source_sha256'])
            event(folder,'retrieval','complete','已核对知识快照和来源，复用初检证据；补证按本轮争议执行')
            trace = dict(trace,reused=True,reused_from=record['reuse_run_id'],
                expansion_seconds=0.0,retrieval_seconds=0.0,rerank_seconds=0.0,
                knowledge_init_seconds=time.perf_counter()-started)
            write(folder/'retrieval.json',trace)
            return cards,trace
        event(folder,'retrieval','running','知识快照已变化，保持原拟合并重新执行初次检索')
    event(folder,'expansion','running','根据拟合与已确认实验资料扩写检索问题')
    if record.get('paper_profile'):
        return retrieve(folder,fit,sample,context,paper=True)
    return retrieve(folder,fit,sample,context)


def execute(folder):
    from .pipeline import BUSY, source_packet, generate_report, model_metrics
    started, timings = time.perf_counter(),{}
    try:
        record = read(folder/'record.json')
        snapshot = read(folder/'sample_snapshot.json')
        sample = snapshot['sample']
        context = dict(sample=sample,confirmed_summary=snapshot['summary']['summary'],
                       source='user_confirmed_workbench_inputs',scenario_kind=sample['scenario_kind'])
        cfg = (l1_run_configuration(folder, paper_profile=record['paper_profile'])
               if record.get('paper_profile') else l1_run_configuration(folder))
        fit,timings['L1_seconds'] = obtain_fit(folder,record,snapshot,context,cfg)
        cards,trace = obtain_context(folder,record,fit,sample,context)
        timings.update({k:trace[k] for k in ('expansion_seconds','retrieval_seconds','rerank_seconds','knowledge_init_seconds')})
        packet = source_packet(snapshot,fit,cards,folder)
        timer = time.perf_counter()
        debated = generate_report(folder,packet)
        outcome,report = debated['outcome'],debated.get('report')
        if report and outcome['status'] != 'complete':
            # Keep a structurally validated draft readable in the same product
            # layout without turning a failed or unresolved review into a pass.
            from .contracts import Report
            write(folder/'report_draft.json',Report.model_validate(report).model_dump())
        review = read(folder/'review.json') if (folder/'review.json').exists() else None
        timings.update(report_and_review_seconds=time.perf_counter()-timer,L3_seconds=outcome['seconds'],
            supplement_seconds=sum(t.get('seconds') or 0 for t in outcome['supplement_trace']),
            final_source_review_seconds=outcome['final_source_review_seconds'],
            backend_analysis_seconds=time.perf_counter()-started)
        audited = review['claims'] if review else []
        numerator = sum(c['grounded'] for c in audited)
        supported = sum(c['cited_sources_support'] for c in audited)
        metrics = dict(timings=timings,model=model_metrics(folder),actual_context_chunks=len(outcome['visible_evidence_ids']),
            context_tokens=outcome['final_context_tokens'],replay=False,
            measurement_scope='imported_remote_L1_to_report' if record.get('remote_fit_id') else 'frozen_L1_to_report' if record.get('reuse_run_id') else 'backend_analysis_including_L1',
            full_backend_end_to_end_seconds=None if record.get('reuse_run_id') or record.get('remote_fit_id') else timings['backend_analysis_seconds'],
            fit_reused=bool(record.get('reuse_run_id') or record.get('remote_fit_id')),
            fit_imported=bool(record.get('remote_fit_id')),fit_source=record.get('fit_source'),
            initial_retrieval_reused=bool(trace.get('reused')),
            debate=dict(status=outcome['status'],rounds=outcome['rounds'],supplement_batches=outcome['supplement_batches']),
            groundedness=dict(numerator=numerator,denominator=len(audited),value=numerator/len(audited),
                protocol='DeepSeek同模型家族逐条来源约束自动评审；不等于独立专家验证') if audited else None,
            citation_support=dict(numerator=supported,denominator=len(audited),value=supported/len(audited)) if audited else None,
            recall=None,context_precision=None,
            retrieval_metric_note='当前输入没有冻结的独立相关性标注，不计算Recall或上下文精确率；精排判断不充当金标。',
            summary_seconds=snapshot['summary']['seconds'],summary_reused=True,
            upload_parse_seconds=sum(a.get('upload_parse_seconds',0) for a in snapshot['attachments']))
        if record.get('reuse_run_id') or record.get('remote_fit_id'):
            metrics.update(new_local_L1_calls=0,new_local_fit_calls=0)
        write(folder/'metrics.json',metrics)
        update(folder,status=outcome['status'],review_status=outcome['status'],completed_at=time.time(),
               report_title=report['title'] if report else None,timings=timings)
        message = ('报告已通过自动来源审查，可阅读与追溯' if outcome['status']=='complete' else
                   '已保留当前拟合与证据；报告仍有争议，请查看未解决问题' if outcome['status']=='unresolved' else
                   '本轮辩论或审查未执行完整，已保留当前拟合与证据')
        event(folder,'complete',outcome['status'],message)
        if report and record.get('report_language') == 'en' and not record.get('paper_profile'):
            # Primary English delivery is complete; translation is a separate cached job.
            from .locales import request_locale
            update(folder,primary_report_ready_at=time.time())
            request_locale(folder,'zh')
    except Exception as exc:
        import traceback
        write(folder/'failure.json',dict(error_type=type(exc).__name__,message=str(exc),traceback=traceback.format_exc()))
        update(folder,status='failed',completed_at=time.time(),error=str(exc),error_type=type(exc).__name__)
        event(folder,'failed','failed',str(exc))
    finally:
        BUSY.release()
