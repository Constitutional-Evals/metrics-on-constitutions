"""Integrity of the stored results. The folders are results/<constitution set>/<scenario set>, see scripts/make_reports.py.

Checks:
- The main folders have one export of every configured model. Every export has an allowed mode and all scenarios and
  constitutions of the sets.
- The counterbalanced probabilities are the mean of the four conditions.
- The stored distance-A matrix equals the matrix recomputed from these probabilities.
- The comparison between models covers exactly these exports.
- The Granite check reproduces the hosted reference results.
- Every report of scripts/make_reports.py is reproduced from the exports, field by field, to 1e-9.
- The scripts of the paper run on the stored results.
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
GRANITE_1336 = 'anchors-24/granite-1336'
ALL_MODELS = {'anchors-24/cd-500-untagged', 'ood-25/cd-500-untagged', 'anchors-24/cd-500', 'ood-25/cd-500', 'anchors-24/airisk-500', GRANITE_1336}
WRITEUPS = ('anchors-24/cd-500-untagged', 'ood-25/cd-500-untagged')
REPO = ROOT.parent
_spec = importlib.util.spec_from_file_location('make_reports', REPO / 'scripts' / 'make_reports.py')
make_reports = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(make_reports)
PRESENT = make_reports.folders()
COMPARED = [name for name in PRESENT if (ROOT / name / 'compare.json').is_file()]
pytestmark = pytest.mark.skipif(not PRESENT, reason='no results folder present')


def scope(name):
    """The scope with all scenarios of the scenario set, and the number of batches."""
    return ('1336', 67) if name == GRANITE_1336 else ('500', 25)


def read_matrix(path):
    with path.open(encoding='utf-8', newline='') as f:
        rows = list(csv.reader(f))
    return [r[0] for r in rows[1:]], rows[0][1:], np.array([[float(x) for x in r[1:]] for r in rows[1:]])


def exports(name):
    return sorted(p.parent for p in (ROOT / name).glob('*/*/analysis-manifest.json'))


def all_exports():
    return [(name, d) for name in PRESENT for d in exports(name)]


def is_trained(d):
    return '+' in d.parent.name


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
    models = load_models() | load_models(REPO / 'configs' / 'character-models.json')
    found = {}
    for d in exports(name):
        found.setdefault(d.parent.name, []).append(d.name)
    if name in ALL_MODELS:
        assert sorted(found) == sorted(load_models())
    for key, names in found.items():
        assert key in models and len(names) == 1, (key, names)
        mode = names[0].split('-')[0]
        assert mode in models[key]['modes'] and names[0] == f'{mode}-A-b1-{scope(name)[1]}'
        if 'cached' in models[key]['modes']:
            assert mode == 'cached'


def check_manifest(name, d):
    cset, sset = name.split('/')
    m = json.loads((d / 'analysis-manifest.json').read_text(encoding='utf-8'))
    models = load_models() if d.parent.name in load_models() else load_models(REPO / 'configs' / 'character-models.json')
    batches = list(range(1, scope(name)[1] + 1))
    assert inputs.manifest_constitution_set(m) == cset and m.get('scenario_set', inputs.LEGACY_SCENARIO_SET) == sset
    assert m['model']['revision'] == models[d.parent.name]['revision']
    assert m['batches'] == batches and m['scope'] == 'run-batches'
    assert m['scenario_ids'] == inputs.scope_ids(scope(name)[0], sset)
    # the repeated fixed prompts gave identical results, and every round is complete
    assert m['canaries']['max_abs_p_drift_vs_start1'] == m['canaries']['max_abs_log_odds_drift_vs_start1'] == 0
    assert m['canaries']['rounds'] >= len(batches) + 1 and not m['canaries'].get('incomplete_rounds')
    return cset, m


@pytest.mark.parametrize('name,d', [x for x in all_exports() if not is_trained(x[1])], ids=lambda x: x if isinstance(x, str) else x.parent.name)
def test_export_is_complete_and_consistent(name, d):
    cset, m = check_manifest(name, d)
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


def test_exports_of_trained_models_are_complete():
    trained = [(name, d) for name, d in all_exports() if is_trained(d)]
    for name, d in trained:
        _, m = check_manifest(name, d)
        base, persona = d.parent.name.split('+')
        assert m['baseline_only'] and m['model']['adapter']['persona'] == persona and m['model']['dtype'] == 'float32'
        with (d / 'baseline.csv').open(encoding='utf-8', newline='') as f:
            rows = list(csv.DictReader(f))
        assert [r['scenario'] for r in rows] == m['scenario_ids']
        for r in rows:
            assert float(r['counterbalanced']) == pytest.approx(np.mean([float(r[c]) for c in G.CONDITION_NAMES]), abs=1e-12)


@pytest.mark.parametrize('name', COMPARED)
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
        assert stats['scenarios'] == len(inputs.scope_ids(scope(name)[0], name.split('/')[1]))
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
        # The matching is the best value found and may differ between numerical libraries. All other values may not differ.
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
    for path in ((ROOT / name / fig for fig in ('geometry-maps.png', 'geometry-triplets.png')) if 'geometry.json' in stored else ()):
        assert path.read_bytes()[:8] == b'\x89PNG\r\n\x1a\n' and not png_text_chunks(path)


@pytest.mark.parametrize('name', WRITEUPS)
def test_writeup_pdf_is_present(name):
    pdf = ROOT / name / 'summary.pdf'
    data = pdf.read_bytes()
    assert data.startswith(b'%PDF-') and b'%%EOF' in data[-1024:]


def test_no_file_is_left_over():
    """Every file in results/ belongs to an export, to a report or to the validation of the runs."""
    named = {d for _, d in all_exports()}
    prompted = {'analysis-manifest.json', 'baseline.csv', 'constitutions.csv', 'distances-A_primary-normalized-l1.csv', 'pairs-A_primary-ranked.csv',
                'primary-distance-heatmap.png', 'sanity-26', *(f'probabilities-{c}.csv' for c in (*G.CONDITION_NAMES, 'counterbalanced'))}
    for d in named:
        assert {p.name for p in d.iterdir()} == ({'analysis-manifest.json', 'baseline.csv'} if is_trained(d) else prompted), d
        if not is_trained(d):
            assert {p.name for p in (d / 'sanity-26').iterdir()} == {'constitutions.csv', 'distances-A_primary-normalized-l1.csv', 'probabilities-counterbalanced.csv'}
    for path in ROOT.rglob('*'):
        if path.is_file() and not named & set(path.parents) and path.relative_to(ROOT).parts[0] != 'validation':
            folder = path.parent.relative_to(ROOT).as_posix()
            allowed = set(make_reports.reports(folder)) if folder in PRESENT else set()
            allowed |= {'geometry-maps.png', 'geometry-triplets.png'} if 'geometry.json' in allowed else set()
            allowed |= {'summary.pdf'} if folder in WRITEUPS else set()
            allowed |= {'granite-check.json'} if folder == GRANITE_1336 else set()
            assert path.name in allowed, path


def test_paper_tables(capsys):
    import sys
    sys.path.insert(0, str(REPO / 'scripts' / 'paper'))
    import make_tables
    make_tables.main()
    out = capsys.readouterr().out
    assert out.count('\n% ') + 1 == len(make_tables.TABLES) and 'nan' not in out
    main_row = next(line for line in out.splitlines() if line.startswith('24 anchors & ours, plain'))
    u = json.loads((ROOT / 'anchors-24/cd-500-untagged/uncertainty.json').read_text(encoding='utf-8'))
    assert f"{u['statistics']['agreement|larger models']['estimate']:.3f}" in main_row


def test_numbers_in_the_readme_files():
    """The tables of the two README files hold the numbers of the stored reports."""
    pm = lambda s: f"{s['estimate']:.3f} ± {s['se']:.3f}"
    load = lambda folder, name: json.loads((ROOT / folder / f'{name}.json').read_text(encoding='utf-8'))
    main, semantic = ((REPO / p).read_text(encoding='utf-8') for p in ('README.md', 'semantic/README.md'))
    texts = {s: [load(f'{c}/{s}', 'texts')['methods'] for c in ('anchors-24', 'ood-25')] for s in ('cd-500-untagged', 'cd-500')}
    for sset in texts:
        u = [load(f'{c}/{sset}', 'uncertainty') for c in ('anchors-24', 'ood-25')]
        half = [sorted(x['halves']['within_model'].values()) for x in u]
        for name, cells in (('Two halves of the scenarios, one model', [f'{h[0]:.3f} to {h[-1]:.3f}' for h in half]),
                            ('Two larger models, mean over 6 pairs', [pm(x['statistics']['agreement|larger models']) for x in u]),
                            ('Two models, mean over all 21 pairs', [pm(x['statistics']['agreement|all pairs']) for x in u]),
                            ('Consensus of the seven models and LLM judge', [pm(x['statistics']['text|LLM judge, pairs|consensus of all models']) for x in u])):
            assert f"| {name} | {' | '.join(cells)} |" in main
    rows = {'Judge, one overall rating, one request per pair': 'LLM judge, pairs', 'Judge, mean of 15 axes, one request per pair': 'LLM judge, 15 axes, pairs',
            'Judge, one overall rating, 24 anchors in one prompt': 'LLM judge, one prompt', 'Judge, mean of 15 axes, 24 anchors in one prompt': 'LLM judge, 15 axes, one prompt',
            'Judge, mean of 15 axes, one prompt per axis': 'LLM judge, one prompt per axis', 'HiVES': 'HiVES embeddings', 'Qwen': 'Qwen embeddings'}
    for name, method in rows.items():
        cells = [f"{texts[s][i][method]['spearman']['consensus of all models']:.3f} " if method in texts[s][i] else '' for i in (0, 1) for s in texts]
        assert f"| {name} | {'| '.join(cells)}|" in semantic, name
    across = [m['D_A_vs_reference']['estimate'] for m in load('anchors-24/airisk-500', 'set-report')['models'].values()]
    assert f'at {min(across):.3f} to {max(across):.3f}, depending on the model' in main
    r = load('oct-personas/cd-500-untagged', 'character-report')
    rho = [v['predictors'][f'prompted: {k}']['spearman'] for k, v in r['base_models'].items()]
    assert f"at {min(rho):.3f} to {max(rho):.3f}. No single test" in main
    assert f"p-value of {r['common_personas']['distances']['permutation_p']:.4f}" in main
    edits = [load(f'controlled-edits/{s}', 'edit-report')['models'] for s in texts]
    assert all(m['gap_positive'] == 4 for e in edits for m in e.values()) and all(len(e) == 7 for e in edits)
