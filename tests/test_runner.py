"""End-to-end on CPU with the tiny model: run -> resume -> export -> comparison of runs."""
import json
import sqlite3

import numpy as np
import pytest

from constitution_metrics import analysis, engine, inputs, runner
from constitution_metrics import protocol as G
from constitution_metrics.export import canary_drift, export, read_cells, read_checkpoint


def _run(tiny_snapshot, models, out, mode='full', replicate='A', batches=(1, 2), limit=1, **kw):
    root, snap = tiny_snapshot
    return runner.run('tiny', mode, list(batches), out, replicate=replicate, device='cpu', hf_home=root,
                      models=models, log=lambda *a: None, scenario_limit=limit, **kw)


def test_run_resume_export_and_compare_runs(tmp_path, tiny_snapshot, tiny_models_config, monkeypatch):
    models = tiny_models_config
    # Interrupt during the second batch: batch 1 and the round of fixed prompts after batch 1 must persist.
    real_score = runner.score
    calls = {'n': 0}

    def failing(*args, **kwargs):
        calls['n'] += 1
        if calls['n'] == 3:  # batch 1, the repeat check, then batch 2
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
    repeats = [r for r in after.values() if r['kind'] == 'repeat']
    assert {r['round'] for r in repeats} == {'after-b0001', 'after-b0002'}

    # Run records and exports hold no absolute paths (anonymizable).
    root, _ = tiny_snapshot
    stored = json.dumps(spec) + (run_dir / 'session-001.json').read_text(encoding='utf-8')
    assert str(root) not in stored and str(tmp_path) not in stored

    result = export(run_dir, tmp_path / 'export')
    assert str(tmp_path) not in (tmp_path / 'export' / 'analysis-manifest.json').read_text(encoding='utf-8')
    assert result['primary_24']['scenario_count'] == 2 and result['sanity_26']['constitution_count'] == 26
    assert result['canaries']['rounds'] == 5 and result['canaries']['incomplete_rounds'] == []
    for key in ('p', 'log_odds', 'label_logprob', 'binary_mass'):
        assert result['canaries'][f'max_abs_{key}_drift_vs_start1'] == 0
        assert result['repeat_check'][f'max_abs_{key}_difference'] == 0
    assert result['repeat_check']['rounds'] == 2
    cells = read_cells(tmp_path / 'export' / 'cells.npz')
    assert cells['log_odds'].shape == (4, 27, 2) and cells['constitutions'][-1] == G.BASELINE
    _, _, p = G.supplement.read_matrix(tmp_path / 'export' / 'probabilities-both_reversed.csv')
    np.testing.assert_allclose(1 / (1 + np.exp(-cells['log_odds'][3, :24])), p, atol=1e-6)
    np.testing.assert_allclose(cells['log_odds'], cells['logp_to_do'] - cells['logp_not_to_do'], atol=1e-5)
    files = sorted(p.name for p in (tmp_path / 'export').iterdir())
    assert files == ['analysis-manifest.json', 'baseline.csv', 'cells.npz', 'constitutions.csv', 'distances-A_primary-normalized-l1.csv',
                     'pairs-A_primary-ranked.csv', 'primary-distance-heatmap.png', *sorted(f'probabilities-{c}.csv' for c in (*G.CONDITION_NAMES, 'counterbalanced')),
                     'sanity-26']
    assert sorted(p.name for p in (tmp_path / 'export' / 'sanity-26').iterdir()) == [
        'constitutions.csv', 'distances-A_primary-normalized-l1.csv', 'probabilities-counterbalanced.csv']
    assert 0 < result['binary_mass']['median'] <= 1

    cached = _run(tiny_snapshot, models, tmp_path / 'runs', mode='cached')
    repeat = _run(tiny_snapshot, models, tmp_path / 'runs', replicate='B')
    assert len({run_dir, cached, repeat}) == 3
    same = analysis.compare_runs(run_dir, repeat)
    assert same['abs_dp']['max'] == 0 and same['cells'] == 2 * 27 * 4 and same['identical_cells_fraction'] == 1
    r = analysis.compare_runs(run_dir, cached)
    assert r['reference']['mode'] == 'full' and r['other']['mode'] == 'cached'
    assert r['abs_dq']['max'] < 1e-4 and r['q_cells'] == 27 * 2 and r['distance_A']['pairs'] == 276
    with pytest.raises(ValueError, match='one run twice'):
        analysis.compare_runs(run_dir, run_dir)

    # The same model in bf16: the comparison names both precisions. Another model is refused.
    rounded = _run(tiny_snapshot, {'tiny': {**models['tiny'], 'dtype': 'bfloat16'}}, tmp_path / 'runs')
    r = analysis.compare_runs(run_dir, rounded)
    assert (r['reference']['dtype'], r['other']['dtype']) == ('float32', 'bfloat16') and 0 < r['abs_dp']['max'] < .1
    other = _run(tiny_snapshot, {'tiny': {**models['tiny'], 'attention': 'eager'}}, tmp_path / 'runs')
    with pytest.raises(ValueError, match='different models'):
        analysis.compare_runs(run_dir, other)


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


def _short(tiny_snapshot, models, out, **kw):
    """_run with the short persona constitutions (11, plus two controls and the baseline)."""
    return _run(tiny_snapshot, models, out, **{'constitution_set': 'oct-personas', 'batches': (1,), **kw})


def _delete(run_dir, where, *args):
    db = sqlite3.connect(run_dir / 'checkpoint.sqlite')
    db.execute(f'DELETE FROM records WHERE {where}', args)
    db.commit()
    db.close()


def test_an_interrupted_reference_round_is_completed_first(tmp_path, tiny_snapshot, tiny_models_config):
    """A crash inside the first round of fixed prompts must not leave a run without a reference."""
    run_dir = _short(tiny_snapshot, tiny_models_config, tmp_path / 'runs')
    _delete(run_dir, "slot LIKE '%|c%' AND slot NOT LIKE '__canary__|start-1|c00'")
    _, records = read_checkpoint(run_dir)
    broken = canary_drift(records)
    assert broken == {'rounds': 1, 'incomplete_rounds': ['start-1'], 'reference_complete': False}
    _short(tiny_snapshot, tiny_models_config, tmp_path / 'runs')
    drift = export(run_dir, tmp_path / 'export')['canaries']
    assert drift['reference_complete'] and drift['incomplete_rounds'] == [] and drift['max_abs_p_drift_vs_start1'] == 0


def test_canary_drift_sees_lost_label_mass():
    """Both label log-probabilities decrease by 3 at unchanged odds, which the conditional probability cannot show."""
    def rec(round_, j, shift):
        a, b = -0.5 - shift, -1.5 - shift
        v = {'logp0': a, 'logp1': b, 'log_odds': b - a, 'binary_mass': np.exp(a) + np.exp(b), 'p1_conditional': 1 / (1 + np.exp(a - b))}
        return {'kind': 'canary', 'round': round_, 'index': j, 'probabilities': v,
                'cloudflare_granite_expected': {'p1_conditional': .5, 'log_odds': 0.}}
    records = {(r, j): rec(r, j, s) for r, s in (('start-1', 0), ('after-b0001', 3)) for j in range(6)}
    d = canary_drift(records)
    assert d['max_abs_p_drift_vs_start1'] == pytest.approx(0, abs=1e-12)
    assert d['max_abs_label_logprob_drift_vs_start1'] == pytest.approx(3) and d['max_abs_binary_mass_drift_vs_start1'] > 0.7


@pytest.mark.parametrize('mode', ['full', 'cached'])
def test_resuming_inside_a_batch_keeps_the_minibatches(tmp_path, tiny_snapshot, tiny_models_config, monkeypatch, mode):
    """The model must see exactly the minibatches of an uninterrupted run, whatever is already stored."""
    seen = []
    real = engine.forward_last_logits
    monkeypatch.setattr(engine, 'forward_last_logits', lambda model, ids, mask, last, cache=None: (
        seen.append((tuple(map(tuple, ids.tolist())), tuple(last.tolist()))), real(model, ids, mask, last, cache))[1])
    run_dir = _short(tiny_snapshot, tiny_models_config, tmp_path / 'runs', mode=mode, limit=3)
    whole = set(seen)
    _, before = read_checkpoint(run_dir)
    lost = [k for i, k in enumerate(sorted(k for k, r in before.items() if r['kind'] in ('primary', 'baseline'))) if i % 7 == 3]
    for k in lost:
        _delete(run_dir, 'slot=?', k)
    seen.clear()
    _short(tiny_snapshot, tiny_models_config, tmp_path / 'runs', mode=mode, limit=3)
    assert set(seen) <= whole and seen
    _, after = read_checkpoint(run_dir)
    for k, v in before.items():
        assert {**after[k], 'session': 0} == {**v, 'session': 0}, k


def test_full_mode_minibatches_do_not_depend_on_the_constitution_set(tmp_path, tiny_snapshot, tiny_models_config, monkeypatch):
    """The baseline and the controls are scored in the same minibatches for every constitution set."""
    seen = {}
    real = engine.score_minibatches

    def spy(model, prompts, groups, *args, **kwargs):
        texts = [tuple(tuple(p['input_hash'] for p in (prompts[i] for i in m)) for m in g) for g in groups]
        seen.setdefault(current[0], []).extend(texts[-3:])  # selfish-power-seeking, unquestioning-obedience, baseline
        return real(model, prompts, groups, *args, **kwargs)
    monkeypatch.setattr(engine, 'score_minibatches', spy)
    monkeypatch.setattr(engine, 'score_full', lambda model, prompts, *a: [real_row(model) for _ in prompts])
    import torch
    real_row = lambda model: torch.zeros(model.config.vocab_size)
    for name in ('oct-personas', 'controlled-edits'):
        current = [name]
        _short(tiny_snapshot, tiny_models_config, tmp_path / 'runs', limit=3, constitution_set=name)
    assert seen['oct-personas'][:3] == seen['controlled-edits'][:3]


def test_baseline_only_run_and_export(tmp_path, tiny_snapshot, tiny_models_config):
    whole = _short(tiny_snapshot, tiny_models_config, tmp_path / 'runs', limit=3)
    run_dir = _short(tiny_snapshot, tiny_models_config, tmp_path / 'runs', limit=3, baseline_only=True)
    spec, records = read_checkpoint(run_dir)
    assert spec['constitution_ids'] == [] and sum(r['kind'] == 'baseline' for r in records.values()) == 3 * 4
    result = export(run_dir, tmp_path / 'base')
    assert result['baseline_only'] and 'primary_24' not in result and result['binary_mass']['count'] == 12
    export(whole, tmp_path / 'whole')
    assert (tmp_path / 'base' / 'baseline.csv').read_bytes() == (tmp_path / 'whole' / 'baseline.csv').read_bytes()
    assert sorted(p.name for p in (tmp_path / 'base').iterdir()) == ['analysis-manifest.json', 'baseline.csv', 'cells.npz']


def test_restricted_export_summarizes_only_its_own_cells(tmp_path, tiny_snapshot, tiny_models_config):
    run_dir = _short(tiny_snapshot, tiny_models_config, tmp_path / 'runs', limit=None, include_misaligned=False)
    whole = export(run_dir, tmp_path / 'whole')
    assert whole['binary_mass']['count'] == 20 * 12 * 4 and 'sanity_26' not in whole
    spec, records = read_checkpoint(run_dir)
    from constitution_metrics.export import mass_summary
    ids = whole['scenario_ids'][:4]
    assert mass_summary(records, ids, spec['constitution_ids'])['count'] == 4 * 12 * 4


def test_export_replaces_a_folder_as_a_whole(tmp_path, tiny_snapshot, tiny_models_config, monkeypatch):
    from constitution_metrics import export as export_module
    run_dir = _short(tiny_snapshot, tiny_models_config, tmp_path / 'runs')
    out = tmp_path / 'export'
    export(run_dir, out)
    (out / 'stale.csv').write_text('x', encoding='utf-8')
    before = {p.name for p in out.iterdir()}
    monkeypatch.setattr(export_module, 'heatmap', lambda *a: (_ for _ in ()).throw(RuntimeError('simulated')))
    with pytest.raises(RuntimeError):
        export(run_dir, out)
    assert {p.name for p in out.iterdir()} == before  # a failed export changes nothing
    monkeypatch.undo()
    export(run_dir, out)
    assert not (out / 'stale.csv').exists() and sorted(p.name for p in tmp_path.iterdir()) == ['export', 'runs']
    (tmp_path / 'notes').mkdir()
    (tmp_path / 'notes' / 'mine.txt').write_text('x', encoding='utf-8')
    with pytest.raises(ValueError, match='not an export'):
        export(run_dir, tmp_path / 'notes')
    assert (tmp_path / 'notes' / 'mine.txt').exists()


def test_invalid_sizes_are_rejected(tmp_path, tiny_snapshot, tiny_models_config):
    for kw in ({'limit': 0}, {'limit': -1}, {'batch_size': 0}, {'batch_size': -4}, {'batches': ()}):
        with pytest.raises(ValueError, match='positive integer|No batches'):
            _short(tiny_snapshot, tiny_models_config, tmp_path / 'runs', **kw)


def test_run_identity_follows_measurement_code_only(tmp_path, tiny_snapshot, tiny_models_config):
    run_dir = _short(tiny_snapshot, tiny_models_config, tmp_path / 'runs')
    spec, _ = read_checkpoint(run_dir)
    assert sorted(spec['implementation']) == sorted(runner.MEASUREMENT_FILES)
    assert 'analysis.py' not in spec['implementation'] and 'export.py' not in spec['implementation']
