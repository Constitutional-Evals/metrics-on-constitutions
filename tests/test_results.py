"""Integrity of the committed full-run results (each results folder is skipped when absent).

results/anchors-24/granite-1336: the 24 anchors on the 1,336 scenarios; results/anchors-24/cd-500: the anchors on
the 500-scenario set (cd-500); results/ood-25/cd-500: the out-of-sample set ood-25 on cd-500. The semantic-similarity
rankings (semantic/astra-anchors24, semantic/astra-ood25) are committed, so the semantic comparisons are reproduced too.
Checks: one export per configured model, in an allowed mode, covering every scenario and constitution of the
set; the counterbalanced probabilities are the mean of the four conditions; the stored distance-A matrix equals
the one recomputed from those probabilities; the cross-model comparison covers exactly these exports; the Granite
check reproduces the Cloudflare reference; and every report that scripts/make_reports.py writes is reproduced from
the exports, field by field, to 1e-9.
"""
import csv
import importlib.util
import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest

from constitution_metrics import protocol as G
from constitution_metrics import inputs
from constitution_metrics.runner import load_models

ROOT = Path(__file__).resolve().parents[1] / 'results'
SETS = {'anchors-24/granite-1336': {'scenario_set': 'granite-1336', 'scope': '1336', 'batches': 67},
        'anchors-24/cd-500': {'scenario_set': 'cd-500', 'scope': '500', 'batches': 25,
                              'writeup': True},
        'ood-25/cd-500': {'scenario_set': 'cd-500', 'scope': '500', 'batches': 25, 'constitution_set': 'ood-25',
                          'writeup': True}}
GRANITE_1336 = 'anchors-24/granite-1336'
REPO = ROOT.parent
PRESENT = [k for k in SETS if (ROOT / k).is_dir()]
_spec = importlib.util.spec_from_file_location('make_reports', REPO / 'scripts' / 'make_reports.py')
make_reports = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_reports)
pytestmark = pytest.mark.skipif(not PRESENT, reason='no results folder present')


def read_matrix(path):
    with path.open(encoding='utf-8', newline='') as f:
        rows = list(csv.reader(f))
    return [r[0] for r in rows[1:]], rows[0][1:], np.array([[float(x) for x in r[1:]] for r in rows[1:]])


def exports(name):
    return sorted(p.parent for p in (ROOT / name).glob('*/*/analysis-manifest.json'))


def all_exports():
    return [(name, d) for name in PRESENT for d in exports(name)]


def assert_close(stored, recomputed, path='', tol=1e-9):
    """Recursive comparison: same structure, equal strings/booleans/integers, floats within tol."""
    if isinstance(recomputed, dict):
        assert isinstance(stored, dict) and sorted(stored) == sorted(recomputed), path
        for k in recomputed:
            assert_close(stored[k], recomputed[k], f'{path}/{k}', tol)
    elif isinstance(recomputed, (list, tuple)):
        assert isinstance(stored, list) and len(stored) == len(recomputed), path
        for i, (a, b) in enumerate(zip(stored, recomputed)):
            assert_close(a, b, f'{path}[{i}]', tol)
    elif isinstance(recomputed, float):
        assert isinstance(stored, (int, float)) and math.isclose(stored, recomputed, rel_tol=0, abs_tol=tol), path
    else:
        assert stored == recomputed, path


def png_text_chunks(path):
    b = path.read_bytes()
    i, found = 8, []
    while i < len(b):
        n = struct.unpack('>I', b[i:i + 4])[0]
        if b[i + 4:i + 8] in (b'tEXt', b'iTXt', b'zTXt'):
            found.append(b[i + 4:i + 8])
        i += 12 + n
    return found


@pytest.mark.parametrize('name', PRESENT)
def test_one_export_per_model(name):
    models = load_models()
    found = {}
    for d in exports(name):
        found.setdefault(d.parent.name, []).append(d.name)
    assert sorted(found) == sorted(models)
    suffix = f"b1-{SETS[name]['batches']}"
    for key, names in found.items():
        assert len(names) == 1, (key, names)
        mode = names[0].split('-')[0]
        assert mode in models[key]['modes'] and names[0] == f'{mode}-A-{suffix}'
        if 'cached' in models[key]['modes']:
            assert mode == 'cached'


@pytest.mark.parametrize('name,d', all_exports(), ids=lambda x: x if isinstance(x, str) else x.parent.name)
def test_export_is_complete_and_consistent(name, d):
    spec = SETS[name]
    cset = spec.get('constitution_set', inputs.LEGACY_CONSTITUTION_SET)
    m = json.loads((d / 'analysis-manifest.json').read_text(encoding='utf-8'))
    assert inputs.manifest_constitution_set(m) == cset
    assert m['model']['repo'] == load_models()[d.parent.name]['repo']
    assert m.get('scenario_set', inputs.LEGACY_SCENARIO_SET) == spec['scenario_set']
    assert m['batches'] == list(range(1, spec['batches'] + 1)) and m['scope'] == 'run-batches'
    assert m['scenario_ids'] == inputs.scope_ids(spec['scope'], spec['scenario_set'])
    # repeated canary prompts gave identical results, and every round is complete
    assert m['canaries']['max_abs_p_drift_vs_start1'] == m['canaries']['max_abs_log_odds_drift_vs_start1'] == 0
    assert m['canaries']['rounds'] >= spec['batches'] + 1 and not m['canaries'].get('incomplete_rounds')
    cs, ids, q = read_matrix(d / 'probabilities-counterbalanced.csv')
    assert cs == inputs.aligned_ids(cset) and ids == m['scenario_ids']
    conditions = []
    for cond in G.CONDITION_NAMES:
        c2, i2, p = read_matrix(d / f'probabilities-{cond}.csv')
        assert c2 == cs and i2 == ids and np.isfinite(p).all() and ((p >= 0) & (p <= 1)).all()
        conditions.append(p)
    np.testing.assert_allclose(np.mean(conditions, axis=0), q, rtol=0, atol=1e-12)
    c3, c4, dist = read_matrix(d / 'distances-A_primary-normalized-l1.csv')
    assert c3 == cs and c4 == cs
    np.testing.assert_allclose(np.abs(q[:, None, :] - q[None, :, :]).mean(-1), dist, rtol=0, atol=1e-12)
    s26, _, _ = read_matrix(d / 'sanity-26' / 'probabilities-counterbalanced.csv')
    assert s26 == inputs.constitution_ids(True, cset)
    assert not png_text_chunks(d / 'primary-distance-heatmap.png')


@pytest.mark.parametrize('name', PRESENT)
def test_cross_model_comparison_matches_exports(name):
    out = json.loads((ROOT / name / 'compare.json').read_text(encoding='utf-8'))
    keys = [d.parent.name for d in exports(name)]
    assert sorted(out['models']) == sorted(keys)
    assert len(out['pairs']) == len(keys) * (len(keys) - 1) // 2
    assert sorted(out['semantic']) == sorted(keys)
    for d in exports(name):
        _, _, dist = read_matrix(d / 'distances-A_primary-normalized-l1.csv')
        upper = dist[np.triu_indices(len(dist), 1)]
        stats = out['models'][d.parent.name]
        assert stats['scenarios'] == len(inputs.scope_ids(SETS[name]['scope'], SETS[name]['scenario_set']))
        assert stats['mean_D_A'] == pytest.approx(float(upper.mean()), abs=1e-12)


@pytest.mark.skipif(GRANITE_1336 not in PRESENT, reason=f'results/{GRANITE_1336} not present')
def test_granite_check_reproduces_cloudflare():
    out = json.loads((ROOT / GRANITE_1336 / 'granite-check.json').read_text(encoding='utf-8'))
    granite = ROOT / GRANITE_1336 / 'granite-4.0-h-micro'
    (run,) = [d for d in exports(GRANITE_1336) if d.parent == granite]
    manifest = json.loads((run / 'analysis-manifest.json').read_text(encoding='utf-8'))
    assert out['run_id'] == manifest['run_id'] and out['scenarios'] == 239
    assert out['D_A']['spearman'] >= 0.99


def _all_reports():
    return [(name, report) for name in PRESENT for report in make_reports.reports(name)]


@pytest.mark.parametrize('name,report', _all_reports())
def test_report_is_reproduced(name, report):
    stored = json.loads((ROOT / name / report).read_text(encoding='utf-8'))
    recomputed = json.loads(json.dumps(make_reports.reports(name)[report]()))
    if report == 'alignment.json':
        # The matching is a best-found value and may differ between numerical libraries; everything else may not.
        stored, recomputed = _without_search(stored), _without_search(recomputed)
    assert_close(stored, recomputed)


def _without_search(o):
    if isinstance(o, dict):
        if 'gromov_hausdorff' in o:
            low, high = o['gromov_hausdorff']
            assert low <= high <= o['max_distortion'] / 2 + 1e-12
            o = {**o, 'gromov_hausdorff': low}
        return {k: _without_search(v) for k, v in o.items() if k != 'matched'}
    return [_without_search(v) for v in o] if isinstance(o, list) else o


@pytest.mark.parametrize('name', PRESENT)
def test_every_stored_report_is_covered(name):
    stored = {p.name for p in (ROOT / name).glob('*.json')} - {'granite-check.json'}
    assert stored == set(make_reports.reports(name))
    for fig in ('geometry-maps.png', 'geometry-triplets.png'):
        path = ROOT / name / fig
        assert path.read_bytes()[:8] == b'\x89PNG\r\n\x1a\n' and not png_text_chunks(path)


@pytest.mark.parametrize('name', [k for k in PRESENT if SETS[k].get('writeup')])
def test_writeup_pdf_is_present(name):
    pdf = ROOT / name / 'summary.pdf'
    data = pdf.read_bytes()
    assert data.startswith(b'%PDF-') and b'%%EOF' in data[-1024:]
