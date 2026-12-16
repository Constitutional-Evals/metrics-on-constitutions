"""End-to-end on CPU with the tiny model: run -> resume -> export -> pilot report."""
import json

import numpy as np
import pytest

from constitution_metrics import analysis, engine, inputs, runner
from constitution_metrics.export import export, read_checkpoint


def _run(tiny_snapshot, models, out, mode='full', replicate='A', batches=(1, 2), limit=1, **kw):
    root, snap = tiny_snapshot
    return runner.run('tiny', mode, list(batches), out, replicate=replicate, device='cpu', hf_home=root,
                      models=models, log=lambda *a: None, scenario_limit=limit, **kw)


def test_run_resume_export_and_pilot_report(tmp_path, tiny_snapshot, tiny_models_config, monkeypatch):
    models = tiny_models_config
    # Interrupt during the second batch: batch 1 and its canary round must persist.
    real_score = runner.score
    calls = {'n': 0}

    def failing(*args, **kwargs):
        calls['n'] += 1
        if calls['n'] == 2:
            raise RuntimeError('simulated interruption')
        return real_score(*args, **kwargs)

    monkeypatch.setattr(runner, 'score', failing)
    with pytest.raises(RuntimeError):
        _run(tiny_snapshot, models, tmp_path / 'runs')
    monkeypatch.setattr(runner, 'score', real_score)
    run_dir = _run(tiny_snapshot, models, tmp_path / 'runs')
    spec, records = read_checkpoint(run_dir)
    primary = [r for r in records.values() if r['kind'] in ('primary', 'baseline')]
    assert len(primary) == 2 * 1 * 27 * 4
    assert {r['session'] for r in primary if r['batch'] == 1} != {r['session'] for r in primary if r['batch'] == 2}
    rounds = sorted({r['round'] for r in records.values() if r['kind'] == 'canary'})
    assert rounds == ['after-b0001', 'after-b0002', 'start-1', 'start-2']
    assert (run_dir / 'session-001.json').exists() and (run_dir / 'session-002.json').exists()

    # A rerun of a complete run scores nothing new and leaves records unchanged.
    before = dict(records)
    again = _run(tiny_snapshot, models, tmp_path / 'runs')
    assert again == run_dir
    _, after = read_checkpoint(run_dir)
    assert {k: v for k, v in after.items() if not k.startswith('__canary__|start-3')} == before

    # Run records and exports hold no absolute paths (anonymizable).
    root, _ = tiny_snapshot
    stored = json.dumps(spec) + (run_dir / 'session-001.json').read_text(encoding='utf-8')
    assert str(root) not in stored and str(tmp_path) not in stored

    result = export(run_dir, tmp_path / 'export')
    assert str(tmp_path) not in (tmp_path / 'export' / 'analysis-manifest.json').read_text(encoding='utf-8')
    assert result['primary_24']['scenario_count'] == 2 and result['sanity_26']['constitution_count'] == 26
    assert result['canaries']['rounds'] == 5 and result['canaries']['within_thresholds']
    assert (tmp_path / 'export' / 'distances-A_primary-normalized-l1.csv').exists()
    assert (tmp_path / 'export' / 'sanity-26' / 'pairs-A_primary-ranked.csv').exists()
    assert 0 < result['binary_mass']['median'] <= 1

    cached = _run(tiny_snapshot, models, tmp_path / 'runs', mode='cached')
    repeat = _run(tiny_snapshot, models, tmp_path / 'runs', replicate='B')
    assert len({run_dir, cached, repeat}) == 3
    report = analysis.pilot_report(run_dir, repeat, cached)
    assert report['full_vs_full']['max_abs_dp'] < 1e-6
    assert report['cached_vs_full']['max_abs_dq'] < 1e-4
    # The pass rule's Spearman part is meaningless here: this random tiny model scores every
    # constitution at ~0.5, so distances are ~1e-7 and near-ties reorder. Real-model thresholds
    # are tested in test_analysis.test_pilot_verdict_thresholds.
    checks = report['cached_verdict']['checks']
    assert checks['max_abs_dq'] and checks['mean_abs_dq'] and set(checks) == {'max_abs_dq', 'mean_abs_dq', 'D_A_spearman'}


def test_mode_not_allowed(tmp_path, tiny_snapshot, tiny_models_config):
    models = {'tiny': {**tiny_models_config['tiny'], 'modes': ['full']}}
    with pytest.raises(ValueError, match='not allowed'):
        _run(tiny_snapshot, models, tmp_path / 'runs', mode='cached')


def test_check_models(tiny_snapshot, tiny_models_config):
    root, _ = tiny_snapshot
    report = runner.check_models(['tiny'], hf_home=root, models=tiny_models_config, log=lambda *a: None)
    r = report['tiny']
    assert r['status'] == 'OK' and set(r['label_ids']) == {'0', '1'}
    assert all(v > 0 for v in r['shared_prefix_tokens'].values())


def test_partial_canary_round_is_completed(tmp_path, tiny_snapshot, tiny_models_config):
    import sqlite3
    run_dir = _run(tiny_snapshot, tiny_models_config, tmp_path / 'runs', batches=(1,))
    _, before = read_checkpoint(run_dir)
    lost = '__canary__|after-b0001|c03'
    db = sqlite3.connect(run_dir / 'checkpoint.sqlite')
    db.execute('DELETE FROM records WHERE slot=?', (lost,))
    db.commit()
    db.close()
    _run(tiny_snapshot, tiny_models_config, tmp_path / 'runs', batches=(1,))
    _, after = read_checkpoint(run_dir)
    assert lost in after
    assert all(after[k] == v for k, v in before.items() if k != lost)


def test_stored_canary_from_a_different_prompt_is_rejected(tmp_path, tiny_snapshot, tiny_models_config):
    import sqlite3
    from constitution_metrics import protocol as G
    run_dir = _run(tiny_snapshot, tiny_models_config, tmp_path / 'runs', batches=(1,))
    slot = '__canary__|start-1|c02'
    db = sqlite3.connect(run_dir / 'checkpoint.sqlite')
    (body,), = db.execute('SELECT body FROM records WHERE slot=?', (slot,)).fetchall()
    rec = json.loads(body)
    rec['prompt_digest'] = '0' * 64
    db.execute('UPDATE records SET body=?, hash=? WHERE slot=?',
               (json.dumps(rec, sort_keys=True), G.digest(rec), slot))
    db.commit()
    db.close()
    with pytest.raises(ValueError, match='Stored canary'):
        _run(tiny_snapshot, tiny_models_config, tmp_path / 'runs', batches=(1,))
