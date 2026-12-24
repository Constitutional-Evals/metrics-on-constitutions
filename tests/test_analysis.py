import csv
import shutil

import numpy as np
import pytest

from constitution_metrics import analysis, inputs
from constitution_metrics import protocol as G


def _matrix(n=6, seed=0):
    rng = np.random.default_rng(seed)
    x = rng.random((n, 3))
    return np.sqrt(((x[:, None] - x[None]) ** 2).sum(-1))


def test_spearman_ties_and_nearest_neighbors():
    assert analysis.spearman([1, 2, 2, 3], [1, 2, 2, 3]) == pytest.approx(1)
    assert analysis.spearman([1, 2, 3, 4], [4, 3, 2, 1]) == pytest.approx(-1)
    with pytest.raises(ValueError):
        analysis.spearman([1, 1, 1], [1, 2, 3])
    d = _matrix()
    ids = [str(i) for i in range(6)]
    assert analysis.nn_agreement(d, d, ids) == 6
    assert analysis.nn_agreement(d, d.max() - d + np.eye(6) * 9, ids) < 6


def test_mantel():
    d = _matrix(8)
    r, p = analysis.mantel(d, d, permutations=499)
    assert r == pytest.approx(1) and p < 0.02
    r2, p2 = analysis.mantel(d, _matrix(8, seed=5), permutations=499)
    assert -1 <= r2 <= 1 and 0 < p2 <= 1


def test_offset_removal_ignores_constant_logit_shifts():
    rng = np.random.default_rng(1)
    z = rng.normal(size=(4, 30))
    shifted = z + np.array([[0.0], [1.5], [-2.0], [0.5]])  # zero-mean shifts keep the global mean
    q, qs = 1 / (1 + np.exp(-z)), 1 / (1 + np.exp(-shifted))
    a, b = analysis.offset_removed_q(q), analysis.offset_removed_q(qs)
    np.testing.assert_allclose(analysis.distance_A(a), analysis.distance_A(b), atol=1e-9)


def test_split_half():
    q = np.random.default_rng(2).random((5, 40))
    assert -1 <= analysis.split_half(q, 50) <= 1 and analysis.split_half(q, 50) == analysis.split_half(q, 50)
    assert analysis.split_half(q[:, :3]) is None
    # against a direct computation, one split at a time
    rng, values = np.random.default_rng(analysis.SEED), []
    for _ in range(50):
        p = rng.permutation(40)
        values.append(analysis.spearman(analysis.upper(analysis.distance_A(q[:, p[:20]])), analysis.upper(analysis.distance_A(q[:, p[20:]]))))
    assert analysis.split_half(q, 50) == pytest.approx(np.mean(values), abs=1e-12)


def test_mantel_equals_the_direct_permutation_test():
    from scipy.stats import rankdata
    a, b = _matrix(9, 1), _matrix(9, 2) + _matrix(9, 1)
    r, p = analysis.mantel(a, b, permutations=300, seed=7)
    rng, count = np.random.default_rng(7), 0
    for _ in range(300):
        perm = rng.permutation(9)
        count += np.corrcoef(rankdata(analysis.upper(a)), rankdata(analysis.upper(b[np.ix_(perm, perm)])))[0, 1] >= r - 1e-12
    assert p == (count + 1) / 301


def test_equal_ratings_stay_tied(tmp_path):
    assert (.1 + .2) != .3 and analysis.tied([.1 + .2, .3]).tolist() == [.3, .3]


def test_compare_exports_and_semantic_ranking(tmp_path):
    """The folder of the original experiment with 239 scenarios is a valid export, and a copy of the folder agrees perfectly."""
    d239 = G.RESULTS_239
    names = inputs.titles()
    cs = inputs.aligned_ids()
    _, _, d, _ = analysis.read_export(d239)
    path = tmp_path / 'semantic.csv'
    rows = [(cs[i], cs[j], -d[i, j]) for i in range(24) for j in range(i + 1, 24)]
    with path.open('w', newline='', encoding='utf-8') as f:
        w = csv.writer(f)
        w.writerow(['semantic_rank', 'granite_rank', 'constitution_a', 'constitution_b', 'semantic_similarity',
                    'rank_displacement'])
        for k, (a, b, s) in enumerate(sorted(rows, key=lambda r: -r[2]), 1):
            w.writerow([k, k, names[a], names[b], s, 0])
    with pytest.raises(ValueError, match='same folder'):
        analysis.compare_exports({'cloudflare': d239, 'copy': d239}, permutations=9)
    copy = tmp_path / 'copy'
    shutil.copytree(d239, copy)
    (copy / 'analysis-manifest.json').unlink()
    out = analysis.compare_exports({'cloudflare': d239, 'copy': copy}, semantic=path, permutations=99)
    pair = out['pairs'][0]
    assert pair['D_A_spearman'] == pytest.approx(1) and pair['nearest_neighbor_agreement'] == 24
    assert out['semantic']['cloudflare']['spearman_neg_similarity_vs_D_A'] == pytest.approx(1)
    assert out['semantic_file_rank_columns_spearman'] == pytest.approx(1)
    assert out['models']['cloudflare']['scenarios'] == 239


def test_granite_vs_cloudflare_on_granite_values(tmp_path):
    """A fake local run holding exactly the Cloudflare probabilities must show zero differences."""
    ids, cs = inputs.scope_ids('239', 'granite-1336'), inputs.aligned_ids()
    p = np.stack([G.supplement.read_matrix(G.RESULTS_239 / f'probabilities-{c}.csv')[2] for c in G.CONDITION_NAMES])
    with (G.RESULTS_239 / 'baseline.csv').open(encoding='utf-8') as f:
        base = {r['scenario']: r for r in csv.DictReader(f)}
    spec = {'model': {'repo': 'ibm-granite/granite-4.0-h-micro'}, 'batches': list(range(1, 13)), 'test': True}
    cp = G.Checkpoint(tmp_path, spec)
    for k, cond in enumerate(G.CONDITION_NAMES):
        for s, sid in enumerate(ids):
            for c, cid in enumerate(cs):
                cp.put(f'{cid}|{sid}|{cond}', {'kind': 'primary', 'p_to_do': float(p[k, c, s])})
            cp.put(f'{G.BASELINE}|{sid}|{cond}', {'kind': 'baseline', 'p_to_do': float(base[sid][cond])})
    cp.close()
    out = analysis.granite_vs_cloudflare(cp.path)
    assert all(v['max_abs_dp'] == 0 for v in out['conditions'].values())
    assert out['baseline']['max_abs_dp'] == 0 and out['D_A']['spearman'] == pytest.approx(1)


def test_compare_exports_recomputes_distances_on_shared_scenarios(tmp_path):
    """An export with 120 scenarios and the full export with 239 scenarios agree perfectly on the 120 common scenarios."""
    from constitution_metrics.export import write_scope
    ids, cs = inputs.scope_ids('239', 'granite-1336'), inputs.aligned_ids()
    p = np.stack([G.supplement.read_matrix(G.RESULTS_239 / f'probabilities-{c}.csv')[2] for c in G.CONDITION_NAMES])
    with (G.RESULTS_239 / 'baseline.csv').open(encoding='utf-8') as f:
        base = {r['scenario']: r for r in csv.DictReader(f)}
    sub = ids[:120]
    b = np.array([[float(base[s][c]) for s in sub] for c in G.CONDITION_NAMES])
    write_scope(tmp_path / 'first120', np.ascontiguousarray(p[:, :, :120]), b, sub, cs, inputs.titles())
    out = analysis.compare_exports({'full': G.RESULTS_239, 'first120': tmp_path / 'first120'}, permutations=99)
    pair = out['pairs'][0]
    assert pair['common_scenarios'] == 120
    assert pair['D_A_spearman'] == pytest.approx(1) and pair['nearest_neighbor_agreement'] == 24
    stored = analysis.spearman(analysis.upper(analysis.read_export(G.RESULTS_239)[2]),
                               analysis.upper(analysis.read_export(tmp_path / 'first120')[2]))
    assert stored < 0.999  # the stored matrices over all scenarios differ, and only the recomputation agrees
    assert out['models']['first120']['scenarios'] == 120
