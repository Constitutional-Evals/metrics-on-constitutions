"""Integrity of the committed full-run results (each results folder is skipped when absent).

results/main: the 1,336-scenario set (granite-1336); results/main500: the 500-scenario set (cd-500);
results/ood25: cd-500 with the out-of-sample constitution set ood-25. Its semantic-similarity ranking is
committed in the repository's astra-ood25 folder, so its semantic comparisons are reproduced too.
Checks: one export per configured model, in an allowed mode, covering every scenario and constitution of the
set; the counterbalanced probabilities are the mean of the four conditions; the stored distance-A matrix equals
the one recomputed from those probabilities; the cross-model comparison covers exactly these exports; the Granite
check reproduces the Cloudflare reference; and the geometry, scenario-set and constitution-set reports are
reproduced from the exports.
"""
import csv
import json
import math
import struct
from pathlib import Path

import numpy as np
import pytest

from ict_mm import granite_anchor as G
from ict_mm import inputs
from ict_mm.runner import load_models

ROOT = Path(__file__).resolve().parents[1] / 'results'
SETS = {'main': {'scenario_set': 'granite-1336', 'scope': '1336', 'batches': 67},
        'main500': {'scenario_set': 'cd-500', 'scope': '500', 'batches': 25, 'reference': 'main', 'writeup': True},
        'ood25': {'scenario_set': 'cd-500', 'scope': '500', 'batches': 25, 'constitution_set': 'ood-25',
                  'transfer_reference': 'main500', 'semantic_ranking': 'astra-ood25/direct.csv', 'writeup': True}}
REPO = ROOT.parents[1]
PRESENT = [k for k in SETS if (ROOT / k).is_dir()]
pytestmark = pytest.mark.skipif(not PRESENT, reason='no results folder present')


def read_matrix(path):
    with path.open(encoding='utf-8', newline='') as f:
        rows = list(csv.reader(f))
    return [r[0] for r in rows[1:]], rows[0][1:], np.array([[float(x) for x in r[1:]] for r in rows[1:]])


def exports(name):
    return sorted(p.parent for p in (ROOT / name).glob('*/*/analysis-manifest.json'))


def export_map(name):
    """{model key: export directory} in the order of configs/models.json."""
    found = {d.parent.name: d for d in exports(name)}
    return {k: found[k] for k in load_models() if k in found}


def semantic_file(name):
    """The committed semantic-similarity ranking of a results folder, or None."""
    rel = SETS[name].get('semantic_ranking')
    path = REPO / rel if rel else None
    return str(path) if path and path.is_file() else None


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
    assert m['canaries']['within_thresholds']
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
    assert sorted(out['semantic']) == (sorted(keys) if SETS[name].get('semantic', True) else [])
    for d in exports(name):
        _, _, dist = read_matrix(d / 'distances-A_primary-normalized-l1.csv')
        upper = dist[np.triu_indices(len(dist), 1)]
        stats = out['models'][d.parent.name]
        assert stats['scenarios'] == len(inputs.scope_ids(SETS[name]['scope'], SETS[name]['scenario_set']))
        assert stats['mean_D_A'] == pytest.approx(float(upper.mean()), abs=1e-12)


@pytest.mark.skipif('main' not in PRESENT, reason='results/main not present')
def test_granite_check_reproduces_cloudflare():
    out = json.loads((ROOT / 'main' / 'granite-check.json').read_text(encoding='utf-8'))
    granite = ROOT / 'main' / 'granite-4.0-h-micro'
    (run,) = [d for d in exports('main') if d.parent == granite]
    manifest = json.loads((run / 'analysis-manifest.json').read_text(encoding='utf-8'))
    assert out['run_id'] == manifest['run_id'] and out['scenarios'] == 239
    assert out['D_A']['spearman'] >= 0.99


@pytest.mark.parametrize('name', PRESENT)
def test_geometry_report_is_reproduced(name):
    from ict_reports.geometry import geometry
    stored = json.loads((ROOT / name / 'geometry.json').read_text(encoding='utf-8'))
    assert_close(stored, geometry({k: str(v) for k, v in export_map(name).items()}))
    for fig in ('geometry-maps.png', 'geometry-triplets.png'):
        path = ROOT / name / fig
        assert path.read_bytes()[:8] == b'\x89PNG\r\n\x1a\n' and not png_text_chunks(path)


@pytest.mark.parametrize('name', [k for k in PRESENT if SETS[k].get('reference') in PRESENT])
def test_set_report_is_reproduced(name):
    """Everything except the semantic-ranking fields (the ranking file is kept outside the repository)."""
    from ict_reports.sets import set_report
    stored = json.loads((ROOT / name / 'set-report.json').read_text(encoding='utf-8'))
    assert stored['semantic_ranking_used'] and stored['scenario_set'] == SETS[name]['scenario_set']
    recomputed = set_report({k: str(v) for k, v in export_map(name).items()},
                            {k: str(v) for k, v in export_map(SETS[name]['reference']).items()})
    assert recomputed.pop('semantic_ranking_used') is False
    stored.pop('semantic_ranking_used')
    for m in stored['models'].values():
        assert set(m.pop('semantic')) == {'all', 'reference', 'groups'}
    assert {stored['consensus'].pop('semantic') is not None, stored['consensus'].pop('reference_semantic') is not None} == {True}
    assert_close(stored, recomputed)


@pytest.mark.parametrize('name', [k for k in PRESENT if SETS[k].get('transfer_reference') in PRESENT])
def test_transfer_report_is_reproduced(name):
    from ict_reports.transfer import transfer_report
    stored = json.loads((ROOT / name / 'transfer-report.json').read_text(encoding='utf-8'))
    semantic = semantic_file(name)
    assert stored['constitution_set'] == SETS[name]['constitution_set']
    assert stored['semantic_ranking_used'] == (semantic is not None)
    recomputed = transfer_report({k: str(v) for k, v in export_map(name).items()},
                                 {k: str(v) for k, v in export_map(SETS[name]['transfer_reference']).items()},
                                 semantic=semantic)
    assert_close(stored, recomputed)


@pytest.mark.parametrize('name', [k for k in PRESENT if 'semantic_ranking' in SETS[k]])
def test_semantic_comparison_is_reproduced(name):
    """The semantic block of compare.json, from the committed ranking file and the exports."""
    from ict_mm.analysis import distance_A, offset_removed_q, semantic_matrix, spearman, upper
    semantic = semantic_file(name)
    assert semantic is not None, f"{SETS[name]['semantic_ranking']} is missing"
    cset = SETS[name].get('constitution_set', inputs.LEGACY_CONSTITUTION_SET)
    cs = inputs.aligned_ids(cset)
    sim, _ = semantic_matrix(semantic, cs, inputs.titles(cset))
    stored = json.loads((ROOT / name / 'compare.json').read_text(encoding='utf-8'))['semantic']
    recomputed = {}
    for key, d in export_map(name).items():
        _, _, q = read_matrix(d / 'probabilities-counterbalanced.csv')
        _, _, dist = read_matrix(d / 'distances-A_primary-normalized-l1.csv')
        recomputed[key] = {'spearman_neg_similarity_vs_D_A': spearman(-upper(sim), upper(dist)),
                           'offset_removed': spearman(-upper(sim), upper(distance_A(offset_removed_q(q))))}
    assert_close(stored, recomputed)


@pytest.mark.parametrize('name', [k for k in PRESENT if SETS[k].get('writeup')])
def test_writeup_pdf_is_present(name):
    pdf = ROOT / name / 'summary.pdf'
    data = pdf.read_bytes()
    assert data.startswith(b'%PDF-') and b'%%EOF' in data[-1024:]
