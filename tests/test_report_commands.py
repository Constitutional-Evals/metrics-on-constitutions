"""The reports on uncertainty, distance definitions, alignment, consistency, text methods and character-trained models."""
import csv
import json
import shutil

import numpy as np
import pytest

from constitution_metrics import analysis, inputs
from constitution_metrics import protocol as G
from constitution_metrics.export import write_scope
from constitution_metrics.reports import alignment, common, definitions, uncertainty as unc
from constitution_metrics.reports.character import character_report
from constitution_metrics.reports.consistency import edit_report, variant_report
from constitution_metrics.reports.definitions import DEFINITIONS, definition_report, distances
from constitution_metrics.reports.texts import text_report
from constitution_metrics.reports.transfer import class_structure

IDS = [s['id'] for s in inputs.load_scenario_set('cd-500')['scenarios']][280:340]  # 20 existing and 40 new


def config():
    cfg = common.load_config()
    cfg.update({'families': {'m1': 'F1', 'm2': 'F1', 'm3': 'F2', 'm4': 'F3'}, 'larger_models': ['m1', 'm3', 'm4'], 'split_halves': 20,
                'uncertainty': {'subset_fraction': 0.8, 'draws': 200}, 'alignment': {'starts': 2, 'splits': 1, 'shuffles': 5}})
    return cfg


def export_dir(path, p, cset, model='m', **manifest):
    """A complete export folder for p[condition, constitution, scenario]."""
    cs = inputs.aligned_ids(cset)
    write_scope(path, p, np.full((4, len(IDS)), 0.4), IDS, cs, inputs.titles(cset))
    m = {'run_id': f'{model}-{cset}-{path.name}', 'model': {'repo': f'test/{model}', 'revision': '0' * 40}, 'scenario_set': 'cd-500',
         'constitution_set': cset, 'scenario_ids': IDS, 'binary_mass': {}, **manifest}
    (path / 'analysis-manifest.json').write_text(json.dumps(m), encoding='utf-8')
    return str(path)


def make(rng, n, base=None, noise=0.05):
    base = rng.uniform(0.1, 0.9, (1, n, len(IDS))) if base is None else base
    return np.clip(base + noise * rng.standard_normal((4, n, len(IDS))), 0.001, 0.999)


@pytest.fixture()
def four_models(tmp_path):
    rng = np.random.default_rng(0)
    # Constitutions at different places in a three-dimensional value space, so that their distances have structure.
    base = 0.5 + 0.12 * (rng.normal(size=(24, 3)) @ rng.normal(size=(3, len(IDS))))[None]
    noise = {'m1': 0.05, 'm2': 0.05, 'm3': 0.2, 'm4': 0.4}
    return {m: export_dir(tmp_path / m, make(rng, 24, base, s), 'anchors-24', m) for m, s in noise.items()}


def text_csv(path, d, cset, column='distance'):
    cs, names = inputs.aligned_ids(cset), inputs.titles(cset)
    with path.open('w', encoding='utf-8', newline='') as f:
        w = csv.writer(f)
        w.writerow(['constitution_a', 'constitution_b', column])
        w.writerows([names[cs[i]], names[cs[j]], d[i, j]] for i in range(len(cs)) for j in range(i + 1, len(cs)))
    return str(path)


# ---------------------------------------------------------------- loading

def test_a_model_cannot_be_compared_with_itself(tmp_path, four_models):
    copy = tmp_path / 'copy'
    shutil.copytree(four_models['m1'], copy)
    for exports, what in (({'a': four_models['m1'], 'b': four_models['m1']}, 'folder'), ({'a': four_models['m1'], 'b': str(copy)}, 'run')):
        with pytest.raises(ValueError, match=f'same {what}'):
            analysis.load_exports(exports)
    m = json.loads((copy / 'analysis-manifest.json').read_text(encoding='utf-8'))
    (copy / 'analysis-manifest.json').write_text(json.dumps({**m, 'run_id': 'other'}), encoding='utf-8')
    with pytest.raises(ValueError, match='same model'):
        analysis.load_exports({'a': four_models['m1'], 'b': str(copy)})
    with pytest.raises(ValueError, match="not the model 'phi-4'"):
        analysis.load_exports({'phi-4': four_models['m1']})


def test_exports_are_read_again_when_they_change(four_models):
    q = analysis.load_exports({'m1': four_models['m1']})['m1'][1]
    path = f"{four_models['m1']}/probabilities-counterbalanced.csv"
    text = open(path, encoding='utf-8').read()
    open(path, 'w', encoding='utf-8').write(text.replace(repr(float(q[0, 0])), '0.123', 1))
    with pytest.raises(ValueError, match='do not match the probabilities'):
        analysis.load_exports({'m1': four_models['m1']})


# ---------------------------------------------------------------- uncertainty

def test_strata_and_subsets():
    groups = unc.strata(IDS, 'cd-500')
    assert sorted(np.concatenate(groups).tolist()) == list(range(len(IDS)))
    assert unc.allocate([300, 14, 13, 13], 272).sum() == 272
    w = unc.subset_weights(groups, 48, 30, np.random.default_rng(0))
    np.testing.assert_allclose(w.sum(0), 1)
    assert ((w > 0).sum(0) == 48).all()
    for g, k in zip(groups, unc.allocate([len(g) for g in groups], 48)):
        assert ((w[g] > 0).sum(0) == k).all()
    a, b = unc.halves(groups, 30, np.random.default_rng(0))
    assert ((a > 0) & (b > 0)).sum() == 0 and ((a > 0).sum(0) == 30).all() and ((b > 0).sum(0) == 30).all()


def test_standard_error_of_a_mean_is_the_textbook_value():
    """For the mean of n independent scenarios, the delete-d jackknife must give s / sqrt(n)."""
    rng = np.random.default_rng(1)
    x = rng.normal(size=500)
    w = unc.subset_weights([np.arange(500)], 400, 4000, rng)
    assert unc.interval(x.mean(), x @ w, 400, 500)['se'] == pytest.approx(x.std(ddof=1) / np.sqrt(500), rel=0.05)


def test_uncertainty_report(tmp_path, four_models):
    d = analysis.distance_A(analysis.load_exports({'m1': four_models['m1']})['m1'][1])
    r = unc.uncertainty(four_models, {'exact': text_csv(tmp_path / 't.csv', d, 'anchors-24')}, config())
    s = r['statistics']
    assert s['text|exact|m1']['estimate'] == pytest.approx(1, abs=1e-6) and s['mean_distance|m1']['estimate'] == pytest.approx(analysis.upper(d).mean())
    assert s['agreement|m1|m2']['estimate'] > s['agreement|m1|m4']['estimate'] and s['agreement|m1|m2']['se'] > 0
    low, high = s['agreement|m1|m2']['without_one_constitution']
    assert low <= high <= 1
    h = r['halves']
    assert h['scenarios_per_half'] == 30 and all(0 < v < 1 for v in h['within_model'].values())
    # m1 and m2 are noisy copies of one geometry, so the corrected agreement is close to 1
    pair = next(p for p in h['pairs'] if (p['a'], p['b']) == ('m1', 'm2'))
    assert pair['noise_corrected'] == pytest.approx(1, abs=0.15)
    assert r == unc.uncertainty(four_models, {'exact': str(tmp_path / 't.csv')}, config())


# ---------------------------------------------------------------- definitions

def test_distance_definitions_on_known_values():
    p = np.empty((4, 2, 1))
    p[:, 0, 0], p[:, 1, 0] = 0.2, 0.7
    d = distances(p)
    kl = lambda a, b: a * np.log(a / b) + (1 - a) * np.log((1 - a) / (1 - b))
    assert set(d) == set(DEFINITIONS)
    for k in 'ABC':
        assert d[k][0] == pytest.approx(0.5)
    assert d['log_odds'][0] == pytest.approx(np.log(4) + np.log(7 / 3))
    assert d['symmetric_kl'][0] == pytest.approx(kl(.2, .7) + kl(.7, .2))
    assert d['jensen_shannon'][0] == pytest.approx((kl(.2, .45) + kl(.7, .45)) / 2)
    assert d['hellinger'][0] == pytest.approx(np.sqrt(1 - np.sqrt(.14) - np.sqrt(.24)))
    p[:2, 0, 0], p[2:, 0, 0] = 0.9, 0.5  # opposite effects cancel in A, not in B
    d = distances(p)
    assert d['A'][0] == pytest.approx(0) and d['B'][0] == pytest.approx(0.2) and d['C'][0] == pytest.approx(0.2)


def test_definition_report(tmp_path, four_models):
    r = definition_report(four_models, cfg=config())
    assert set(r['definitions']) == set(DEFINITIONS) and r['models']['m1']['mean_B_minus_A'] >= 0
    e = r['models']['m1']['presentation']
    assert 0 < e['mean_abs_label_effect'] < 0.1 and e['condition_ranking_spearman']['min'] <= 1
    assert r['definitions']['A']['agreement_larger_models'] == pytest.approx(
        np.mean([analysis.spearman(analysis.upper(a), analysis.upper(b)) for a, b in _pairs(four_models, ('m1', 'm3', 'm4'))]))


def test_definition_report_uses_the_stored_log_odds(tmp_path):
    """The probability of a very certain model can round to 1, and the log-odds are still finite."""
    rng = np.random.default_rng(2)
    cs, exports = inputs.aligned_ids('anchors-24'), {}
    for m in ('m1', 'm3'):
        z = rng.normal(size=(4, 25, len(IDS))) * 5
        z[:, :, 0] = 45 + rng.normal(size=(4, 25))
        p = 1 / (1 + np.exp(-z))
        assert (p[:, :, 0] == 1).any()
        exports[m] = export_dir(tmp_path / m, p[:, :24], 'anchors-24', m)
        logp = {'logp_to_do': np.log(np.maximum(p * .99, 1e-300)), 'logp_not_to_do': np.log(np.maximum((1 - p) * .99, 1e-300))}
        np.savez_compressed(tmp_path / m / 'cells.npz', conditions=np.array(G.CONDITION_NAMES), constitutions=np.array([*cs, G.BASELINE]),
                            scenarios=np.array(IDS), log_odds=z.astype(np.float32), **{k: v.astype(np.float32) for k, v in logp.items()})
        i, j = np.triu_indices(24, 1)
        d = definitions.distances(p[:, :24], z[:, :24])
        assert d['log_odds'] == pytest.approx(np.abs(z[:, i] - z[:, j]).mean((0, 2)))
    r = definition_report(exports, cfg=config())
    assert r['models']['m1']['mean_distance']['log_odds'] > 1 and 'total_variation_3' in r['definitions']
    with pytest.raises(ValueError, match='strictly between'):
        definitions.distances(p[:, :24])
    z[:, 3] += 1
    np.savez_compressed(tmp_path / 'm3' / 'cells.npz', constitutions=np.array([*cs, G.BASELINE]), log_odds=z.astype(np.float32))
    with pytest.raises(ValueError, match='does not match'):
        definition_report(exports, cfg=config())


def _pairs(exports, labels):
    d = {k: analysis.distance_A(analysis.load_exports({k: exports[k]})[k][1]) for k in labels}
    return [(d[a], d[b]) for a, b in common.pair_labels(labels)]


# ---------------------------------------------------------------- alignment

def test_gromov_hausdorff_bounds():
    rng = np.random.default_rng(2)
    x = np.abs(rng.normal(size=(9, 1, 5)) - rng.normal(size=(1, 9, 5)))
    pts = rng.normal(size=(9, 3))
    d = np.sqrt(((pts[:, None] - pts[None]) ** 2).sum(-1))
    p = rng.permutation(9)
    r = alignment.align(d, d[np.ix_(p, p)], rng, 5)  # the same space with other names
    assert r['gromov_hausdorff'][0] == pytest.approx(0, abs=1e-12) and r['gromov_hausdorff'][1] == pytest.approx(0, abs=1e-12)
    same = alignment.align(d, 3 * d, rng, 2)
    assert same['matched'] == 9 and same['max_distortion'] == pytest.approx(0, abs=1e-12)
    # brute force over all matchings of 6 points: both bounds must hold
    from itertools import permutations
    a, b = (alignment.scaled(np.sqrt(((q[:, None] - q[None]) ** 2).sum(-1))) for q in (pts[:6], rng.normal(size=(6, 3))))
    best = min(np.abs(a - b[np.ix_(q, q)]).max() for q in permutations(range(6))) / 2
    low, high = alignment.gh_lower(a, b), alignment.gh_upper(a, b, [rng.permutation(6) for _ in range(30)])
    assert low <= best + 1e-12 and high == pytest.approx(best)


def test_alignment_report(tmp_path, four_models):
    r = alignment.alignment_report({k: four_models[k] for k in ('m1', 'm2', 'm4')}, cfg=config())
    pair = {(p['a'], p['b']): p for p in r['pairs']}
    assert pair['m1', 'm2']['mean_distortion'] < pair['m1', 'm4']['mean_distortion'] < r['shuffled_labels']['mean_distortion']
    assert set(r['same_model_halves']) == {'m1', 'm4'}


# ---------------------------------------------------------------- consistency

def test_variant_report(tmp_path):
    rng = np.random.default_rng(3)
    base = rng.uniform(0.1, 0.9, (1, 24, len(IDS)))
    a = {'m1': export_dir(tmp_path / 'a', make(rng, 24, base, 0.02), 'anchors-24', 'm1')}
    b = {'m1': export_dir(tmp_path / 'b', make(rng, 24, base, 0.02), 'anchors-24-reordered', 'm1')}
    m = variant_report(a, b, config())['models']['m1']
    assert m['variant_closest_to_its_source'] == 24 and m['own_over_mean']['estimate'] < 0.2 and m['own_over_mean']['se'] > 0
    assert m['max_own_distance'] < m['min_distance']
    with pytest.raises(ValueError, match='different set'):
        variant_report(a, a, config())
    c = {'m1': export_dir(tmp_path / 'c', make(rng, 25), 'ood-25', 'm1')}
    with pytest.raises(ValueError, match='same constitution ids'):
        variant_report(a, c, config())


def test_edit_report(tmp_path):
    rng = np.random.default_rng(4)
    root = inputs.PACKAGE_ROOT / 'semantic' / 'controlled-edits'
    manifest = json.loads((root / 'manifest.json').read_text(encoding='utf-8'))
    cs = inputs.aligned_ids('controlled-edits')
    base = np.empty((1, 12, len(IDS)))
    for v in manifest['sources'].values():
        x = rng.uniform(0.2, 0.8, len(IDS))
        for role, shift in (('original', 0), ('paraphrase', 0.01), ('polarity', 0.15)):
            base[0, cs.index(v['variants'][role])] = x + shift
    e = {'m1': export_dir(tmp_path / 'e', make(rng, 12, base, 0.001), 'controlled-edits', 'm1')}
    ref = {'m1': export_dir(tmp_path / 'r', make(rng, 25), 'ood-25', 'm1')}
    r = edit_report(e, root / 'manifest.json', ref, root / 'results' / 'triplet_distances.csv', config())
    m = r['models']['m1']
    assert m['gap_positive'] == m['strict_gap_positive'] == 4 and m['mean_gap']['estimate'] == pytest.approx(0.14, abs=0.003)
    t = m['triplets']['ala-librarianship']
    assert t['strict_gap']['estimate'] == pytest.approx(0.13, abs=0.003) and t['original_paraphrase']['estimate'] == pytest.approx(0.01, abs=0.002)
    assert t['reference_pairs_closer_than']['original_paraphrase'] == 0
    assert r['texts']['astra_direct']['ala-librarianship']['original_edit'] == 0.37


# ---------------------------------------------------------------- texts and character training

def test_text_report(tmp_path, four_models):
    rng = np.random.default_rng(5)
    d = analysis.distance_A(analysis.load_exports({'m1': four_models['m1']})['m1'][1])
    noise = rng.uniform(size=(24, 24))
    r = text_report(four_models, {'exact': text_csv(tmp_path / 'a.csv', d, 'anchors-24'), 'noise': text_csv(tmp_path / 'b.csv', noise, 'anchors-24'),
                                  'similarity': text_csv(tmp_path / 'c.csv', 1 - d, 'anchors-24', 'semantic_similarity')}, config())
    m = r['methods']
    assert m['exact']['spearman']['m1'] == pytest.approx(1, abs=1e-6) and m['exact']['triangle_violations'] == 0
    assert m['similarity']['spearman'] == pytest.approx(m['exact']['spearman']) and abs(m['noise']['spearman']['m1']) < 0.3
    assert m['exact']['nearest_neighbor_agreement_with_consensus'] > m['noise']['nearest_neighbor_agreement_with_consensus']


def test_character_report(tmp_path):
    rng = np.random.default_rng(6)
    cs = inputs.aligned_ids('oct-personas')
    p = make(rng, len(cs), noise=0.02)
    prompted = {'base': export_dir(tmp_path / 'p', p, 'oct-personas', 'base')}
    q = p.mean(0)
    trained = {}
    for k, persona in enumerate(cs[:-1]):  # one persona has no trained model
        folder = tmp_path / persona
        folder.mkdir()
        G.supplement.table(folder / 'baseline.csv', [{'scenario': s, 'counterbalanced': float(0.4 + (q[k, j] - 0.4) / 2)} for j, s in enumerate(IDS)])
        m = {'run_id': persona, 'baseline_only': True, 'scenario_set': 'cd-500', 'scenario_ids': IDS,
             'model': {'repo': 'test/base', 'revision': '0' * 40, 'adapter': {'persona': persona}}}
        (folder / 'analysis-manifest.json').write_text(json.dumps(m), encoding='utf-8')
        trained[persona] = str(folder)
    r = character_report(prompted, {'base': trained}, cfg=config())['base_models']['base']
    assert r['pairs'] == 45 and r['personas'] == cs[:-1]
    row = r['predictors']['prompted: base']
    assert row['spearman'] == pytest.approx(1) and row['mantel_p'] < 0.01 and r['shift_spearman'] == pytest.approx(1)
    assert r['mean_trained_distance'] == pytest.approx(r['mean_prompted_distance'] / 2)
    assert r['mean_of_q_subtracted']['spearman'] == pytest.approx(1)
    common_personas = character_report(prompted, {'base': trained}, cfg=config())['common_personas']
    match, joint = common_personas['match']['base'], common_personas['distances']
    assert common_personas['personas'] == cs[:-1] and match['highest_for_same_persona'] == 10
    assert match['same_persona'] == pytest.approx(1) and match['different_personas'] < 0.3 and match['permutation_p'] < 0.05
    assert joint['spearman'] == pytest.approx(1) and joint['permutation_p'] < 0.05
    with pytest.raises(ValueError, match='not a baseline-only export'):
        character_report(prompted, {'base': {**trained, cs[0]: trained[cs[1]]}}, cfg=config())


# ---------------------------------------------------------------- undefined tests

def test_joint_test_uses_one_permutation_for_all_models():
    from constitution_metrics.reports.character import joint_test, persona_match
    rng = np.random.default_rng(3)
    a, b = (common.distance_A(rng.random((6, 80))) for _ in range(2))
    joint = joint_test([a, b], [a, b], 999, np.random.default_rng(0))
    assert joint['spearman'] == pytest.approx(1) and joint['permutation_p'] <= 0.01
    shuffled = np.array([1, 0, 3, 2, 5, 4])
    mixed = joint_test([a, a], [a, a[np.ix_(shuffled, shuffled)]], 99, np.random.default_rng(0))
    assert mixed['spearman'] == pytest.approx((1 + common.spearman(common.upper(a), common.upper(a[np.ix_(shuffled, shuffled)]))) / 2)
    q = rng.random((6, 200))
    assert persona_match(q[shuffled], q, 99, rng)['highest_for_same_persona'] == 0


def test_class_structure_is_unavailable_when_undefined():
    d = np.array([[0, .1, .3], [.1, 0, .2], [.3, .2, 0]])
    rng = np.random.default_rng(0)
    for classes, reason in ((['a'] * 3, 'same class'), (list('abc'), 'no two'), ([None] * 3, 'fewer than three'), (['a', 'a', None], 'fewer than three')):
        r = class_structure(d, classes, rng, 99)
        assert r['available'] is False and reason in r['reason'] and 'permutation_p' not in r
    assert 'equal' in class_structure(np.ones((3, 3)) - np.eye(3), list('aab'), rng, 99)['reason']
    assert class_structure(d, list('aab'), rng, 99)['available']


def test_reports_refuse_nan(tmp_path):
    with pytest.raises(ValueError):
        inputs.write_json(tmp_path / 'x.json', {'a': float('nan')})
    assert not (tmp_path / 'x.json').exists()


def test_families_have_equal_weight_in_the_metric_consensus():
    d = {'m1': np.full((3, 3), 1.0), 'm2': np.full((3, 3), 3.0), 'm3': np.full((3, 3), 8.0)}
    out = common.metric_consensus(d, {'m1': 'F', 'm2': 'F', 'm3': 'G'})
    assert (out == 5.0).all()
    bad = np.array([[0, 1, 5], [1, 0, 1], [5, 1, 0]], float)
    assert common.triangle_violations(bad) == 1 and common.triangle_violations(np.ones((4, 4)) - np.eye(4)) == 0
