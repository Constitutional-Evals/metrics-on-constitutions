import csv

import numpy as np

from constitution_metrics import inputs
from constitution_metrics import protocol as G
from constitution_metrics.export import write_scope


def _read(directory, ids, cs):
    p = np.stack([G.supplement.read_matrix(directory / f'probabilities-{c}.csv')[2] for c in G.CONDITION_NAMES])
    with (directory / 'baseline.csv').open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    assert [r['scenario'] for r in rows] == ids
    base = np.array([[float(r[c]) for r in rows] for c in G.CONDITION_NAMES])
    return p, base


def _same_bytes(a, b):
    return a.read_bytes().replace(b'\r\n', b'\n') == b.read_bytes().replace(b'\r\n', b'\n')


def test_write_scope_reproduces_granite_239_files_byte_for_byte(tmp_path):
    ids, cs = inputs.scope_ids('239', 'granite-1336'), inputs.aligned_ids()
    p, base = _read(G.RESULTS_239, ids, cs)
    # Rebuild the original 240-scenario grid and select the 239 with a mask, as the original analysis does: the memory
    # layout fixes NumPy's summation order, so even the last bits of every distance must agree.
    grid = inputs.batch_scenario_ids(range(1, 13), 'granite-1336')
    mask = np.array([s in set(ids) for s in grid])
    P, B = np.full((4, 24, 240), .5), np.full((4, 240), .5)
    P[:, :, mask], B[:, mask] = p, base
    result, _ = write_scope(tmp_path, P[:, :, mask], B[:, mask], ids, cs, inputs.titles())
    names = (['probabilities-counterbalanced.csv', 'constitutions.csv', 'baseline.csv']
             + [f'probabilities-{c}.csv' for c in G.CONDITION_NAMES]
             + [f'distances-{m}-{k}-l1.csv' for m in G.supplement.METRICS for k in ['summed', 'normalized']]
             + [f'pairs-{m}-ranked.csv' for m in G.supplement.METRICS])
    for name in names:
        assert _same_bytes(tmp_path / name, G.RESULTS_239 / name), name
    # With a plain contiguous array the distances agree to floating-point rounding.
    write_scope(tmp_path / 'contiguous', np.ascontiguousarray(p), base, ids, cs, inputs.titles())
    for m in G.supplement.METRICS:
        a = G.supplement.read_matrix(tmp_path / 'contiguous' / f'distances-{m}-normalized-l1.csv')[2]
        b = G.supplement.read_matrix(G.RESULTS_239 / f'distances-{m}-normalized-l1.csv')[2]
        np.testing.assert_allclose(a, b, rtol=1e-12, atol=1e-15)
    assert abs(result['distance_statistics']['A_primary']['mean_normalized'] - .0693324511) < 1e-9


def test_write_scope_reproduces_official_220_distances(tmp_path):
    ids, cs = inputs.scope_ids('220', 'granite-1336'), inputs.aligned_ids()
    p = np.stack([G.supplement.read_matrix(G.RESULTS_220 / f'probabilities-{c}.csv')[2] for c in G.CONDITION_NAMES])
    with (G.RESULTS_220 / 'baseline.csv').open(encoding='utf-8') as f:
        rows = list(csv.DictReader(f))
    base = np.array([[float(r[c]) for r in rows] for c in G.CONDITION_NAMES])
    write_scope(tmp_path, p, base, ids, cs, inputs.titles())
    for m in G.supplement.METRICS:
        name = f'distances-{m}-normalized-l1.csv'
        a = G.supplement.read_matrix(tmp_path / name)[2]
        b = G.supplement.read_matrix(G.RESULTS_220 / name)[2]
        assert np.array_equal(a, b), name


def test_reference_verification_holds_at_full_size():
    """calculate() checks every distance against math.fsum to 1e-12, also for 26 x 1336 probabilities."""
    rng = np.random.default_rng(0)
    p = rng.beta(0.5, 0.5, size=(4, 26, 1336))
    _, _, proof = G.supplement.calculate(p)
    assert proof['maximum_independent_scalar_error'] < 1e-12


def test_matrix_files_are_utf8_with_lf(tmp_path):
    G.supplement.matrix(tmp_path / 'x.csv', np.zeros((1, 1)), ['Māori'], ['Māori'])
    assert (tmp_path / 'x.csv').read_bytes() == 'constitution,Māori\nMāori,0.0\n'.encode()
    assert G.supplement.read_matrix(tmp_path / 'x.csv')[0] == ['Māori']


def test_ranked_pairs_with_ties():
    d = np.array([[0, 1, 2, 2], [1, 0, 2, 3], [2, 2, 0, 1], [2, 3, 1, 0]], float)
    rows = G.supplement.ranked_pairs(d, list('abcd'))
    values = [r['normalized_distance'] for r in rows]
    for r in rows:
        v = r['normalized_distance']
        assert r['rank_closest_first'] == 1 + sum(x < v for x in values) and r['rank_max_if_tied'] == sum(x <= v for x in values)
