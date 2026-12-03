from dataclasses import replace
from pathlib import Path

import pytest

from xafs_agent.config import XafsConfig
from xafs_agent.workbench import common, debate, execution, model, paper, pipeline


def test_fixed_window_requires_every_endpoint():
    options = dict(kmin=2.5, kmax=12, rmin=1, rmax=3)
    paper.validate_fixed_window(options)
    for field in options:
        with pytest.raises(ValueError, match='before the first fit'):
            paper.validate_fixed_window({**options, field: None})
    with pytest.raises(ValueError, match='rmin < rmax'):
        paper.validate_fixed_window({**options, 'rmin': 3})
    assert pipeline.l1_task_arguments({'compare_candidates': True}, fixed_window=True)[
        'comparison_intent'] == 'same_domain_models'


def test_named_candidate_is_bound_to_source_and_hash(tmp_path):
    spectrum = tmp_path / 'spectrum.dat'
    spectrum.write_text('1 2\n2 3\n')
    cif = tmp_path / 'candidate.cif'
    cif.write_text('candidate contents')
    manifest = tmp_path / 'case.json'
    common.write(manifest, dict(sample={'name': 'reference', 'question': 'R?', 'absorber': 'Co'},
        spectrum=spectrum.name, candidate_id='candidate', fit=dict(kmin=3, kmax=12, rmin=1, rmax=3)))
    catalog = tmp_path / 'catalog.json'
    common.write(catalog, dict(candidates={'candidate': dict(
        cif=cif.name, absorber='Co', source='reviewed candidate', sha256=common.sha(cif))}))
    case, _, selected, origin = paper.load_case(manifest, catalog)
    assert selected == cif
    assert case.l1_memory_mode == 'progressive'
    assert origin['source'] == 'reviewed candidate'
    assert origin['kind'] == 'catalog_candidate'
    cif.write_text('changed')
    with pytest.raises(ValueError, match='hash mismatch'):
        paper.load_case(manifest, catalog)


def test_inline_entry_reuses_workbench_run_and_freezes_candidate(tmp_path, monkeypatch):
    monkeypatch.setattr(pipeline, 'ROOT', tmp_path)
    monkeypatch.setattr(common, 'ROOT', tmp_path)
    case = paper.PaperCase.model_validate(dict(
        sample={'name': 'test', 'question': 'R?', 'absorber': 'Co'},
        spectrum='spec.dat', candidate_cif='candidate.cif',
        fit=dict(kmin=3, kmax=12, rmin=1, rmax=3)))
    spectrum, cif = (tmp_path / name for name in ('spec.dat', 'candidate.cif'))
    spectrum.write_text('spectrum')
    cif.write_text('structure')
    from xafs_agent.workbench import assets
    monkeypatch.setattr(assets, 'preview', lambda path, role: {
        'kind': 'table' if role == 'EXAFS' else 'structure'
    })
    structure = dict(kind='catalog_candidate', id='Co', source='candidate source', sha256=common.sha(cif))
    folder = paper.prepare_case(case, spectrum, cif, structure)
    captured = {}

    def fake_execute(run_folder):
        captured.update(common.read(run_folder / 'sample_snapshot.json'))
        common.update(run_folder, status='complete')
        pipeline.BUSY.release()

    monkeypatch.setattr(pipeline, 'execute', fake_execute)
    profile = dict(window_policy='fixed_before_first_fit', l1_memory_mode='progressive')
    run = pipeline.start_run(folder, case.fit.model_dump(), paper_profile=profile, inline=True)
    assert run['status'] == 'complete'
    assert run['paper_profile'] == profile
    assert run['options']['kmax'] == 12
    assert captured['attachments'][1]['candidate_model'] == structure
    assert captured['summary']['input_hash'] == pipeline.input_hash(captured)


def test_paper_fit_budgets_and_memory_are_isolated(tmp_path, monkeypatch):
    monkeypatch.setattr(model, 'configuration', lambda: replace(XafsConfig(), max_fit_calls=8))
    cfg = execution.l1_run_configuration(tmp_path / 'runs' / 'run', paper_profile={
        'l1_memory_mode': 'progressive', 'fit_constraints': 'bounded'
    })
    assert (cfg.max_fit_calls, cfg.max_llm_rounds, cfg.max_tool_calls) == (3, 12, 30)
    assert cfg.l1_memory_mode == 'progressive'
    assert Path(cfg.memory_dir) == tmp_path / 'memory'
    assert cfg.scientific_options['strict_fit_window'] is True
    assert cfg.scientific_options['bounded_fit_profile'] == 's342-bounded-v1'
    assert cfg.scientific_options['max_nfev'] == 400


def test_graph_supplement_preserves_initial_document_versions(tmp_path, monkeypatch):
    from xafs_agent.kb import targeted
    pipeline.knowledge.cache_clear()
    monkeypatch.delenv('XAFS_WEKNORA_RECALL', raising=False)
    initial = pipeline.knowledge(paper=True)
    assert initial.provider == 'weknora'
    assert initial.include_graph is False
    common.write(tmp_path / 'retrieval.json', dict(paper_profile=True, provider='weknora',
        weknora_version_keys=['snapshot-v1'], knowledge_revision='revision-v1'))
    monkeypatch.setattr(targeted, 'retrieve_supplement', lambda **kwargs: kwargs)
    result = debate.default_supplement(tmp_path, None, [], [], {
        'user_question': 'R?', 'experiment_context': {}, 'canonical_fit': {}
    }, {}, {}, None)
    assert result['base'].include_graph is True
    assert result['base'].requested_versions == {'snapshot-v1'}
    assert result['expected_revision'] == 'revision-v1'
    pipeline.knowledge.cache_clear()


def test_report_tokenizer_loads_from_configured_file(tmp_path, monkeypatch):
    from tokenizers import Tokenizer
    from tokenizers.models import WordLevel

    path = tmp_path / 'tokenizer.json'
    Tokenizer(WordLevel({'[UNK]': 0, 'evidence': 1}, unk_token='[UNK]')).save(str(path))
    monkeypatch.setenv('XAFS_WORKBENCH_TOKENIZER', str(path))
    pipeline.tokenizer.cache_clear()
    try:
        assert pipeline.tokenizer()('evidence')['input_ids'] == [1]
    finally:
        pipeline.tokenizer.cache_clear()


def test_report_tokenizer_explains_missing_configured_file(tmp_path, monkeypatch):
    monkeypatch.setenv('XAFS_WORKBENCH_TOKENIZER', str(tmp_path / 'missing.json'))
    pipeline.tokenizer.cache_clear()
    with pytest.raises(ValueError, match='XAFS_WORKBENCH_TOKENIZER'):
        pipeline.tokenizer()
