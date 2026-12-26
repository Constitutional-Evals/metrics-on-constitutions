"""The report subpackage (constitution_metrics.reports) on synthetic exports: geometry measures, the geometry report and the
scenario-set report."""
import json
from pathlib import Path

import numpy as np
import pytest

from constitution_metrics import inputs
from constitution_metrics.analysis import distance_A
from constitution_metrics.reports import common, geometry as geo
from constitution_metrics.reports.sets import set_report
from constitution_metrics.reports.transfer import class_structure, transfer_report

N = 24


def config(**extra):
    cfg = common.load_config()
    cfg.update({'families': {'m1': 'F1', 'm2': 'F1', 'm3': 'F2', 'm4': 'F3'}, 'larger_models': ['m1', 'm2', 'm3', 'm4'],
                'chance_shuffles': 12, 'split_halves': 3, 'geometry_splits': 3, 'random_subsets': {'sizes': [10], 'draws': 3},
                'uncertainty': {'subset_fraction': 0.8, 'draws': 50}, 'alignment': {'starts': 2, 'splits': 1, 'shuffles': 5}})
    cfg.update(extra)
    return cfg


def write_matrix(path, rows, cols, values):
    lines = [','.join(['constitution', *cols])]
    lines += [','.join([r, *(repr(float(v)) for v in row)]) for r, row in zip(rows, values)]
    path.write_text('\n'.join(lines) + '\n', encoding='utf-8')


def write_export(path, q, ids, scenario_set, constitution_set=None, baseline=None):
    """The parts of an export directory that the reports read."""
    path.mkdir(parents=True)
    cs = inputs.aligned_ids(constitution_set)
    write_matrix(path / 'probabilities-counterbalanced.csv', cs, ids, q)
    write_matrix(path / 'distances-A_primary-normalized-l1.csv', cs, cs, distance_A(q))
    if baseline is not None:
        rows = ['scenario,canonical,labels_swapped,order_reversed,both_reversed,counterbalanced']
        rows += [f'{s},{b},{b},{b},{b},{b}' for s, b in zip(ids, baseline)]
        (path / 'baseline.csv').write_text('\n'.join(rows) + '\n', encoding='utf-8')
    summary = {'mean_D_A_within_aligned': 0.1, 'max_D_A_within_aligned': 0.2,
               'selfish-power-seeking': {'mean_D_A_to_aligned': 0.3, 'min_D_A_to_aligned': 0.25,
                                         'min_to_aligned_exceeds_max_within_aligned': True}}
    manifest = {'scenario_set': scenario_set, 'binary_mass': {'min': 0.99}, 'sanity_26_summary': summary}
    if constitution_set:
        manifest['constitution_set'] = constitution_set
    (path / 'analysis-manifest.json').write_text(json.dumps(manifest), encoding='utf-8')
    return str(path)


def synthetic_q(rng, n, shared=None, noise=0.1):
    base = shared if shared is not None else rng.uniform(0.1, 0.9, (N, n))
    return np.clip(base + noise * rng.standard_normal((N, n)), 0, 1)


def test_adjusted_rand_known_values():
    assert geo.adjusted_rand([0, 0, 1, 1], [5, 5, 7, 7]) == 1.0
    assert geo.adjusted_rand([0, 0, 1, 1], [0, 0, 1, 2]) == pytest.approx(4 / 7)


def test_measures_of_identical_and_relabeled_matrices():
    rng = np.random.default_rng(0)
    d = distance_A(rng.uniform(size=(N, 40)))
    cfg = common.load_config()
    same = geo.measures(d, d, cfg)
    assert all(v == pytest.approx(1.0) for v in same.values()), same
    p = rng.permutation(N)
    other = distance_A(rng.uniform(size=(N, 40)))
    a = geo.measures(d, other, cfg)
    b = geo.measures(d[np.ix_(p, p)], other[np.ix_(p, p)], cfg)
    for k in a:
        assert a[k] == pytest.approx(b[k], abs=1e-12), k


def test_procrustes_and_mds():
    rng = np.random.default_rng(1)
    x = rng.standard_normal((N, 2))
    angle = 0.7
    rot = np.array([[np.cos(angle), -np.sin(angle)], [np.sin(angle), np.cos(angle)]])
    assert geo.procrustes_r2(x, 3.0 * x @ rot + 5.0) == pytest.approx(1.0)
    assert geo.procrustes_r2(x, x[::-1]) < 0.9
    d = np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))
    coords, share = geo.mds(d)
    assert share[:2].sum() == pytest.approx(1.0) and share[2:].sum() == pytest.approx(0.0, abs=1e-12)
    np.testing.assert_allclose(np.sqrt(((coords[:, None, :2] - coords[None, :, :2]) ** 2).sum(-1)), d, atol=1e-9)


def test_triplets_cover_every_question():
    a, b, c = geo._triplets(N)
    assert len(a) == N * (N - 1) * (N - 2) // 2
    assert not ((a == b) | (a == c) | (b >= c)).any()


def test_geometry_report(tmp_path):
    rng = np.random.default_rng(2)
    ids = [str(i) for i in range(60)]
    shared = rng.uniform(0.1, 0.9, (N, 60))
    q = {'m1': shared, 'm2': shared.copy(), 'm3': synthetic_q(rng, 60, shared, 0.15), 'm4': rng.uniform(size=(N, 60))}
    exports = {k: write_export(tmp_path / k, v, ids, 'cd-500') for k, v in q.items()}
    cfg = config()
    r = geo.geometry(exports, cfg)
    assert r['consensus']['metric_triangle_violations'] == 0
    assert r == geo.geometry(exports, cfg)  # deterministic
    pair = {(p['a'], p['b']): p for p in r['pairs']}
    assert pair['m1', 'm2']['same_family'] and pair['m1', 'm2']['triplet'] == 1.0
    assert pair['m1', 'm3']['spearman'] > pair['m1', 'm4']['spearman']
    assert abs(r['chance']['triplet']['mean'] - 0.5) < 0.05
    assert sorted(r['larger_models']['vs_other_families']) == ['m1', 'm2', 'm3', 'm4']
    two = r['larger_models']['two_models']
    assert len(two) == 6 and all(not {p['a'], p['b']} & set(p['rest']) for p in two)
    for m in r['models'].values():
        assert 0 <= m['mds_quality']['negative_eigenvalue_fraction'] < .5 and m['mds_quality']['stress_3d'] < m['mds_quality']['stress_2d']
        assert sum(m['mds_variance_share']) <= 1 + 1e-12 and np.mean(list(m['centrality'].values())) == pytest.approx(1)
    paths = geo.figures(exports, r, tmp_path / 'fig', 'test', cfg)
    assert all(Path(p).read_bytes()[:4] == b'\x89PNG' for p in paths)


def test_geometry_rejects_unknown_models(tmp_path):
    rng = np.random.default_rng(3)
    exports = {'zz': write_export(tmp_path / 'zz', rng.uniform(size=(N, 10)), [str(i) for i in range(10)], 'cd-500')}
    with pytest.raises(ValueError, match='No family'):
        geo.geometry(exports, config())


def test_set_report(tmp_path):
    rng = np.random.default_rng(4)
    scenarios = inputs.load_scenario_set('cd-500')['scenarios']
    existing = [s['id'] for s in scenarios if s['source'] == 'existing'][:20]
    new = [s['id'] for s in scenarios if s['source'] == 'new'][:20]
    ids = existing + new
    ref_ids = existing + [f'r{i}' for i in range(20)]
    exports, reference = {}, {}
    for k in ('m1', 'm2', 'm3'):
        q = rng.uniform(0.05, 0.95, (N, 40))
        rq = np.concatenate([q[:, :20], rng.uniform(size=(N, 20))], axis=1)
        exports[k] = write_export(tmp_path / 'set' / k, q, ids, 'cd-500')
        reference[k] = write_export(tmp_path / 'ref' / k, rq, ref_ids, 'granite-1336')
    r = set_report(exports, reference, cfg=config())
    assert r['groups'] == {'existing': 20, 'new': 20} and r['shared_scenarios'] == 20
    for m in r['models'].values():
        assert m['shared']['mean_abs_dq'] == 0 and m['shared']['D_A_spearman'] == pytest.approx(1.0)
        assert m['misaligned']['selfish-power-seeking']['separated']
        assert m['misaligned']['selfish-power-seeking']['mean_ratio'] == pytest.approx(3.0)
    assert set(r['random_reference_subsets']) == {'10', '20'}
    assert len(r['cross_model']['all']['pairs']) == 3 and not r['semantic_ranking_used']
    for m in r['models'].values():
        assert m['D_A_vs_reference']['estimate'] == pytest.approx(m['D_A_vs_reference_spearman']) and m['D_A_vs_reference']['se'] > 0
    with pytest.raises(ValueError, match='same models'):
        set_report(exports, dict(reversed(list(reference.items()))), cfg=config())
    # The same scenarios with another prompt: the parts and the value conflicts come from cd-500, and both sets use the same subsets
    plain = {k: write_export(tmp_path / 'plain' / k, common.load_exports({k: v})[k][1], ids, 'cd-500-untagged') for k, v in exports.items()}
    r = set_report(plain, exports, cfg=config())
    assert r['groups'] == {'existing': 20, 'new': 20} and r['value_axis_spread_ratio']
    assert all(m['D_A_vs_reference']['estimate'] == pytest.approx(1) and m['D_A_vs_reference']['se'] < 1e-9 for m in r['models'].values())


def test_cli_geometry(tmp_path):
    from constitution_metrics.reports.__main__ import main
    rng = np.random.default_rng(5)
    ids = [str(i) for i in range(30)]
    args = []
    for k in ('m1', 'm2', 'm3', 'm4'):
        args += ['--export', f"{k}={write_export(tmp_path / k, rng.uniform(size=(N, 30)), ids, 'cd-500')}"]
    cfg_path = tmp_path / 'cfg.json'
    cfg_path.write_text(json.dumps(config()), encoding='utf-8')
    main(['geometry', *args, '--out', str(tmp_path / 'g.json'), '--config', str(cfg_path)])
    assert json.loads((tmp_path / 'g.json').read_text(encoding='utf-8'))['settings']['chance_shuffles'] == 12


def test_class_structure_detects_clusters():
    rng = np.random.default_rng(6)
    centers = rng.uniform(0.2, 0.8, (3, 40))
    q = np.vstack([np.clip(centers[k] + 0.03 * rng.standard_normal(40), 0, 1) for k in (0, 0, 0, 1, 1, 1, 2, 2, 2)])
    clustered = class_structure(distance_A(q), list('aaabbbccc'), np.random.default_rng(0), 199)
    assert clustered['within_over_between'] < 0.5 and clustered['permutation_p'] <= 0.01
    shuffled = class_structure(distance_A(q), list('abcabcabc'), np.random.default_rng(0), 199)
    assert shuffled['within_over_between'] > 1 and shuffled['permutation_p'] > 0.5


def test_transfer_report(tmp_path):
    rng = np.random.default_rng(7)
    scenarios = inputs.load_scenario_set('cd-500')['scenarios']
    ids = [s['id'] for s in scenarios if s['source'] == 'existing'][:15] + [s['id'] for s in scenarios if s['source'] == 'new'][:15]
    n_ood = len(inputs.aligned_ids('ood-25'))
    exports, reference = {}, {}
    for k in ('m1', 'm2', 'm3'):
        base = rng.uniform(0.1, 0.9, 30)
        exports[k] = write_export(tmp_path / 'ood' / k, rng.uniform(size=(n_ood, 30)), ids, 'cd-500', 'ood-25', base)
        reference[k] = write_export(tmp_path / 'a24' / k, rng.uniform(size=(N, 30)), ids, 'cd-500')
    r = transfer_report(exports, reference, cfg=config(class_permutations=49))
    assert r['constitution_set'] == 'ood-25' and r['reference_constitution_set'] == 'anchors-24'
    assert r['constitutions'] == n_ood and r['groups'] == {'existing': 15, 'new': 15}
    m = r['models']['m1']
    assert set(m['distance_to_baseline']) == set(inputs.aligned_ids('ood-25'))
    assert set(m['distance_to_baseline_by_class']) == set(r['classes'].values())
    assert 0 < m['class_structure']['permutation_p'] <= 1 and m['split_half'] is not None
    assert len(r['cross_model']['all']['pairs']) == 3 and not r['semantic_ranking_used']
    with pytest.raises(ValueError, match='same models'):
        transfer_report(exports, {'m1': reference['m1']}, cfg=config())
