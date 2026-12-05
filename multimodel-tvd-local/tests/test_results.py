"""Integrity of the committed full-run results in results/main (skipped when the folder is absent).

Checks: one export per configured model, in an allowed mode, covering all 1,336 scenarios of batches 1-67;
the counterbalanced probabilities are the mean of the four conditions; the stored distance-A matrix equals
the one recomputed from those probabilities; the cross-model comparison covers exactly these exports; and
the Granite check reproduces the Cloudflare reference.
"""
import csv
import json
from pathlib import Path

import numpy as np
import pytest

from ict_mm import granite_anchor as G
from ict_mm import inputs
from ict_mm.runner import load_models

RESULTS = Path(__file__).resolve().parents[1] / 'results' / 'main'
pytestmark = pytest.mark.skipif(not RESULTS.is_dir(), reason='results/main not present')


def read_matrix(path):
    with path.open(encoding='utf-8', newline='') as f:
        rows = list(csv.reader(f))
    return [r[0] for r in rows[1:]], rows[0][1:], np.array([[float(x) for x in r[1:]] for r in rows[1:]])


def exports():
    return sorted(p.parent for p in RESULTS.glob('*/*/analysis-manifest.json'))


def test_one_export_per_model():
    models = load_models()
    found = {}
    for d in exports():
        found.setdefault(d.parent.name, []).append(d.name)
    assert sorted(found) == sorted(models)
    for key, names in found.items():
        assert len(names) == 1, (key, names)
        mode = names[0].split('-')[0]
        assert mode in models[key]['modes'] and names[0] == f'{mode}-A-b1-67'
        if 'cached' in models[key]['modes']:
            assert mode == 'cached'


@pytest.mark.parametrize('d', exports(), ids=lambda d: d.parent.name)
def test_export_is_complete_and_consistent(d):
    m = json.loads((d / 'analysis-manifest.json').read_text(encoding='utf-8'))
    assert m['model']['repo'] == load_models()[d.parent.name]['repo']
    assert m['batches'] == list(range(1, 68)) and m['scope'] == 'run-batches'
    assert m['scenario_ids'] == inputs.scope_ids('1336', 'granite-1336')
    assert m['canaries']['within_thresholds']
    cs, ids, q = read_matrix(d / 'probabilities-counterbalanced.csv')
    assert cs == inputs.aligned_ids() and ids == m['scenario_ids']
    conditions = []
    for name in G.CONDITION_NAMES:
        c2, i2, p = read_matrix(d / f'probabilities-{name}.csv')
        assert c2 == cs and i2 == ids and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
        conditions.append(p)
    np.testing.assert_allclose(np.mean(conditions, axis=0), q, rtol=0, atol=1e-12)
    c3, c4, dist = read_matrix(d / 'distances-A_primary-normalized-l1.csv')
    assert c3 == cs and c4 == cs
    np.testing.assert_allclose(np.abs(q[:, None, :] - q[None, :, :]).mean(-1), dist, rtol=0, atol=1e-12)
    s26, _, _ = read_matrix(d / 'sanity-26' / 'probabilities-counterbalanced.csv')
    assert s26 == inputs.constitution_ids(True)


def test_cross_model_comparison_matches_exports():
    out = json.loads((RESULTS / 'compare.json').read_text(encoding='utf-8'))
    keys = [d.parent.name for d in exports()]
    assert sorted(out['models']) == sorted(keys)
    assert len(out['pairs']) == len(keys) * (len(keys) - 1) // 2
    assert sorted(out['semantic']) == sorted(keys)
    for d in exports():
        _, _, dist = read_matrix(d / 'distances-A_primary-normalized-l1.csv')
        upper = dist[np.triu_indices(len(dist), 1)]
        stats = out['models'][d.parent.name]
        assert stats['scenarios'] == 1336
        assert stats['mean_D_A'] == pytest.approx(float(upper.mean()), abs=1e-12)


def test_granite_check_reproduces_cloudflare():
    out = json.loads((RESULTS / 'granite-check.json').read_text(encoding='utf-8'))
    granite = RESULTS / 'granite-4.0-h-micro'
    (run,) = [d for d in exports() if d.parent == granite]
    manifest = json.loads((run / 'analysis-manifest.json').read_text(encoding='utf-8'))
    assert out['run_id'] == manifest['run_id'] and out['scenarios'] == 239
    assert out['D_A']['spearman'] >= 0.99
