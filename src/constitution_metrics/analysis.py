"""Pilot comparisons, the local-vs-Cloudflare Granite check, and cross-model / semantic-ranking comparisons."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

from . import inputs
from . import protocol as G
from .export import arrays, read_checkpoint

S = G.supplement
PACKAGE_ROOT = Path(__file__).resolve().parents[2]
PILOT_PATH = PACKAGE_ROOT / 'configs' / 'pilot.json'


def upper(d):
    return np.asarray(d)[np.triu_indices(len(d), 1)]


def distance_A(q):
    return np.abs(q[:, None, :] - q[None, :, :]).mean(-1)


def spearman(a, b):
    """Tie-aware Spearman (average ranks)."""
    r = float(spearmanr(a, b).statistic)
    if not math.isfinite(r):
        raise ValueError('Degenerate ranking; correlation undefined')
    return r


def nearest_neighbors(d, ids):
    return [min((j for j in range(len(ids)) if j != i), key=lambda j: (d[i, j], ids[j])) for i in range(len(ids))]


def nn_agreement(d1, d2, ids):
    a, b = nearest_neighbors(d1, ids), nearest_neighbors(d2, ids)
    return sum(x == y for x, y in zip(a, b))


def mantel(d1, d2, permutations=9999, seed=20261021):
    """Spearman Mantel test: permute constitution labels of d2; one-sided p for positive association."""
    d1, d2 = np.asarray(d1), np.asarray(d2)
    observed = spearman(upper(d1), upper(d2))
    rng = np.random.default_rng(seed)
    a = rankdata(upper(d1))
    count = 0
    for _ in range(permutations):
        perm = rng.permutation(len(d2))
        b = rankdata(upper(d2[np.ix_(perm, perm)]))
        count += np.corrcoef(a, b)[0, 1] >= observed - 1e-12
    return observed, (count + 1) / (permutations + 1)


def split_half(q, ids):
    """First half versus second half of the scenario schedule (the original Granite experiment's disjoint check), plus Spearman-Brown."""
    half = len(ids) // 2
    if half < 2:
        return None
    d1, d2 = distance_A(q[:, :half]), distance_A(q[:, half:2 * half])
    r = spearman(upper(d1), upper(d2))
    return {'scenarios_per_half': half, 'spearman': r, 'spearman_brown_full': 2 * r / (1 + r) if r > -1 else None}


def offset_removed_q(q, eps=1e-6):
    """Remove each constitution's mean logit (propensity to choose to_do); keep the global mean."""
    z = np.log(np.clip(q, eps, 1 - eps)) - np.log(np.clip(1 - q, eps, 1 - eps))
    z = z - z.mean(axis=1, keepdims=True) + z.mean()
    return 1 / (1 + np.exp(-z))


def compare_runs(reference_dir, other_dir, constitution_ids=None):
    """Cell-level and distance-level differences between two runs over their common batches."""
    spec_a, rec_a = read_checkpoint(reference_dir)
    spec_b, rec_b = read_checkpoint(other_dir)
    if spec_a['model'] != spec_b['model']:
        raise ValueError('Runs are for different models')
    set_name = inputs.spec_scenario_set(spec_a)
    if inputs.spec_scenario_set(spec_b) != set_name:
        raise ValueError('Runs use different scenario sets')
    cset = inputs.spec_constitution_set(spec_a)
    if inputs.spec_constitution_set(spec_b) != cset:
        raise ValueError('Runs use different constitution sets')
    common = [b for b in spec_a['batches'] if b in spec_b['batches']]
    limits = {spec_a.get('scenario_limit'), spec_b.get('scenario_limit')}
    if len(limits) != 1:
        raise ValueError('Runs use different scenario limits')
    ids = inputs.run_scenario_ids(common, limits.pop(), set_name)
    cs = constitution_ids or inputs.aligned_ids(cset)
    wanted = set(ids)
    slots = [s for s in rec_a if s in rec_b and rec_a[s].get('kind') in ('primary', 'baseline')
             and rec_a[s]['scenario_id'] in wanted]
    dp = np.array([abs(rec_a[s]['p_to_do'] - rec_b[s]['p_to_do']) for s in slots])
    dlo = np.array([abs(rec_a[s]['probabilities']['log_odds'] - rec_b[s]['probabilities']['log_odds']) for s in slots])
    pa, _ = arrays(rec_a, ids, cs)
    pb, _ = arrays(rec_b, ids, cs)
    if not (np.isfinite(pa).all() and np.isfinite(pb).all()):
        raise ValueError('Incomplete runs; compare complete batches only')
    qa, qb = pa.mean(0), pb.mean(0)
    dq = np.abs(qa - qb)
    da, db = distance_A(qa), distance_A(qb)
    return {'reference_run_id': Path(reference_dir).name, 'other_run_id': Path(other_dir).name, 'modes': [spec_a['mode'], spec_b['mode']],
            'replicates': [spec_a['replicate'], spec_b['replicate']], 'batches': common, 'cells': len(slots),
            'max_abs_dp': float(dp.max()), 'mean_abs_dp': float(dp.mean()),
            'max_abs_dlog_odds': float(dlo.max()), 'mean_abs_dlog_odds': float(dlo.mean()),
            'identical_cells_fraction': float((dp == 0).mean()),
            'max_abs_dq': float(dq.max()), 'mean_abs_dq': float(dq.mean()),
            'D_A_spearman': spearman(upper(da), upper(db)),
            'D_A_max_abs_difference': float(np.abs(da - db).max()),
            'nearest_neighbor_agreement': nn_agreement(da, db, cs)}


def pilot_verdict(cached_vs_full, thresholds):
    t = thresholds
    checks = {'max_abs_dq': cached_vs_full['max_abs_dq'] < t['max_abs_dq'],
              'mean_abs_dq': cached_vs_full['mean_abs_dq'] < t['mean_abs_dq'],
              'D_A_spearman': cached_vs_full['D_A_spearman'] >= t['min_D_A_spearman']}
    return {'checks': checks, 'pass': all(checks.values()), 'thresholds': t}


def pilot_report(full_a, full_b=None, cached=None):
    cfg = json.loads(PILOT_PATH.read_text(encoding='utf-8'))
    report = {}
    if full_b:
        report['full_vs_full'] = compare_runs(full_a, full_b)
    if cached:
        report['cached_vs_full'] = compare_runs(full_a, cached)
        report['cached_verdict'] = pilot_verdict(report['cached_vs_full'], cfg['cached_thresholds'])
    return report


def read_matrix(path):
    return S.read_matrix(path)


def granite_vs_cloudflare(run_dir):
    """Local Granite run versus the original Granite experiment's committed Cloudflare results on the 239-scenario scope."""
    spec, records = read_checkpoint(run_dir)
    if spec['model']['repo'] != 'ibm-granite/granite-4.0-h-micro':
        raise ValueError('Not a Granite run')
    if inputs.spec_scenario_set(spec) != inputs.LEGACY_SCENARIO_SET:
        raise ValueError(f'The Cloudflare reference covers the {inputs.LEGACY_SCENARIO_SET} scenarios only')
    if inputs.spec_constitution_set(spec) != inputs.LEGACY_CONSTITUTION_SET:
        raise ValueError(f'The Cloudflare reference covers the {inputs.LEGACY_CONSTITUTION_SET} constitutions only')
    ids = inputs.scope_ids('239', inputs.LEGACY_SCENARIO_SET)
    cs = inputs.aligned_ids(inputs.LEGACY_CONSTITUTION_SET)
    p, base = arrays(records, ids, cs)
    if not (np.isfinite(p).all() and np.isfinite(base).all()):
        raise ValueError('Granite run does not cover the 239 scenarios completely')
    out = {'run_id': Path(run_dir).name, 'scenarios': len(ids), 'conditions': {}}
    for k, cond in enumerate(G.CONDITION_NAMES):
        rows, cols, ref = read_matrix(G.RESULTS_239 / f'probabilities-{cond}.csv')
        assert rows == cs and cols == ids
        diff = np.abs(p[k] - ref)
        out['conditions'][cond] = {'max_abs_dp': float(diff.max()), 'mean_abs_dp': float(diff.mean()),
                                   'pearson': float(np.corrcoef(p[k].ravel(), ref.ravel())[0, 1]),
                                   'spearman': spearman(p[k].ravel(), ref.ravel())}
    rows, cols, ref_q = read_matrix(G.RESULTS_239 / 'probabilities-counterbalanced.csv')
    q = p.mean(0)
    out['counterbalanced'] = {'max_abs_dq': float(np.abs(q - ref_q).max()), 'mean_abs_dq': float(np.abs(q - ref_q).mean()),
                              'pearson': float(np.corrcoef(q.ravel(), ref_q.ravel())[0, 1])}
    with (G.RESULTS_239 / 'baseline.csv').open(encoding='utf-8') as f:
        rows_b = list(csv.DictReader(f))
    assert [r['scenario'] for r in rows_b] == ids
    ref_base = np.array([[float(r[c]) for r in rows_b] for c in G.CONDITION_NAMES])
    out['baseline'] = {'max_abs_dp': float(np.abs(base - ref_base).max()), 'mean_abs_dp': float(np.abs(base - ref_base).mean())}
    _, _, ref_d = read_matrix(G.RESULTS_239 / 'distances-A_primary-normalized-l1.csv')
    d = distance_A(q)
    out['D_A'] = {'spearman': spearman(upper(d), upper(ref_d)), 'pearson': float(np.corrcoef(upper(d), upper(ref_d))[0, 1]),
                  'local_mean': float(upper(d).mean()), 'cloudflare_mean': float(upper(ref_d).mean()),
                  'nearest_neighbor_agreement': nn_agreement(d, ref_d, cs)}
    return out


def export_constitution_set(path):
    """Constitution set of an export directory: from its analysis manifest, else anchors-24 (older exports and
    the original Granite experiment's)."""
    manifest = Path(path) / 'analysis-manifest.json'
    if not manifest.is_file():
        return inputs.LEGACY_CONSTITUTION_SET
    return inputs.manifest_constitution_set(json.loads(manifest.read_text(encoding='utf-8')))


def read_export(path):
    """Distances A and counterbalanced q from an export directory (ours or the original Granite experiment's)."""
    path = Path(path)
    cs, cols, d = read_matrix(path / 'distances-A_primary-normalized-l1.csv')
    rows, ids, q = read_matrix(path / 'probabilities-counterbalanced.csv')
    if rows != cs or cols != cs:
        raise ValueError(f'Inconsistent export: {path}')
    return cs, ids, d, q


def semantic_matrix(csv_path, cs, names):
    """A semantic-similarity ranking file as a symmetric matrix over constitution ids (matched by full name).

    Required columns: constitution_a, constitution_b (full names, i.e. the constitutions' titles),
    semantic_similarity. Rows for constitutions outside ``cs`` are ignored.
    """
    by_name = {names[c]: c for c in cs}
    sim = np.full((len(cs), len(cs)), np.nan)
    with Path(csv_path).open(encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f)
                if r['constitution_a'] in by_name and r['constitution_b'] in by_name]
    for r in rows:
        a, b = by_name[r['constitution_a']], by_name[r['constitution_b']]
        i, j = cs.index(a), cs.index(b)
        sim[i, j] = sim[j, i] = float(r['semantic_similarity'])
    np.fill_diagonal(sim, np.nan)
    if np.isnan(upper(sim)).any():
        raise ValueError(f'Semantic ranking file does not cover all {len(cs) * (len(cs) - 1) // 2} pairs')
    return sim, rows


def _on_common_scenarios(a, b):
    """Counterbalanced q of two exports restricted to their shared scenarios (in a's order)."""
    _, ids_a, _, qa = a
    _, ids_b, _, qb = b
    position_b = {s: j for j, s in enumerate(ids_b)}
    common = [s for s in ids_a if s in position_b]
    if len(common) < 2:
        raise ValueError('Fewer than two shared scenarios')
    ia = [ids_a.index(s) for s in common]
    ib = [position_b[s] for s in common]
    return common, qa[:, ia], qb[:, ib]


def compare_exports(exports, semantic=None, permutations=9999):
    """exports: {label: directory}, all from one constitution set; on its aligned constitutions.

    Per model: statistics on its own scenarios. Model pairs: distances recomputed on the scenarios
    both exports share. Semantic ranking: against each model's full-scope distances (constitutions are
    matched to the ranking file by their titles).
    """
    sets = {export_constitution_set(v) for v in exports.values()}
    if len(sets) != 1:
        raise ValueError(f'Exports come from different constitution sets: {sorted(sets)}')
    cset = sets.pop()
    loaded = {k: read_export(v) for k, v in exports.items()}
    cs = inputs.aligned_ids(cset)
    names = inputs.titles(cset)
    for k, (c, ids, d, q) in loaded.items():
        if c != cs:
            raise ValueError(f'{k}: constitution order differs from constitution set {cset!r}')
        if not np.allclose(d, distance_A(q), rtol=0, atol=1e-12):
            raise ValueError(f'{k}: stored distances do not match its probabilities')
    labels = list(loaded)
    out = {'models': {}, 'pairs': [], 'semantic': {}}
    for k in labels:
        _, ids, d, q = loaded[k]
        out['models'][k] = {'scenarios': len(ids), 'mean_D_A': float(upper(d).mean()),
                            'mean_p_to_do_by_constitution': dict(zip(cs, q.mean(1).tolist())),
                            'split_half': split_half(q, ids),
                            'offset_removed_D_A_spearman_vs_raw': spearman(upper(distance_A(offset_removed_q(q))), upper(d))}
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            common, qa, qb = _on_common_scenarios(loaded[a], loaded[b])
            da, db = distance_A(qa), distance_A(qb)
            r, pval = mantel(da, db, permutations)
            ra = spearman(upper(distance_A(offset_removed_q(qa))), upper(distance_A(offset_removed_q(qb))))
            out['pairs'].append({'a': a, 'b': b, 'common_scenarios': len(common), 'D_A_spearman': r,
                                 'mantel_p': pval, 'nearest_neighbor_agreement': nn_agreement(da, db, cs),
                                 'offset_removed_D_A_spearman': ra})
    if semantic:
        sim, rows = semantic_matrix(semantic, cs, names)
        for k in labels:
            d = loaded[k][2]
            out['semantic'][k] = {'spearman_neg_similarity_vs_D_A': spearman(-upper(sim), upper(d)),
                                  'offset_removed': spearman(-upper(sim), upper(distance_A(offset_removed_q(loaded[k][3]))))}
        if rows and {'semantic_rank', 'granite_rank'} <= set(rows[0]):
            out['semantic_file_rank_columns_spearman'] = spearman([float(r['semantic_rank']) for r in rows],
                                                                  [float(r['granite_rank']) for r in rows])
    return out
