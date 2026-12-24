"""Constitution geometries as metric spaces: distortion and Gromov-Hausdorff distance.

Every distance matrix is divided by the mean distance, so the comparison does not depend on the scale. For two matrices X and Y over the same
constitutions the report gives:

  mean_distortion, max_distortion  |X_ij - Y_ij| for the same constitutions in both matrices
  gromov_hausdorff                 bounds on d_GH(X, Y) = 1/2 min over correspondences of the maximum distortion, which
                                   does not use the constitutions' names:
                                   lower  1/2 of the largest, over constitutions x, of the smallest Hausdorff distance
                                          between the distance profile {X(x, .)} and a profile {Y(y, .)}, and vice versa
                                          (a correspondence of distortion e pairs every x with some y whose profiles
                                          lie within e of one another), or half the difference of the diameters
                                   upper  1/2 of the smallest maximum distortion found over one-to-one matchings
  matched                          constitutions matched to themselves by the one-to-one matching with the smallest
                                   sum of squared distortions found (names are not used)

The matchings come from a local search with a fixed seed. The upper bound and ``matched`` are the best values found.
"""
from __future__ import annotations

import warnings

import numpy as np
from scipy.optimize import quadratic_assignment

from constitution_metrics import inputs
from constitution_metrics.analysis import semantic_matrix

from .common import (distance_A, load_config, load_exports, metric_consensus, pair_labels, require_constitutions, single_grid, upper)


def scaled(d):
    d = np.asarray(d, float)
    return d / upper(d).mean()


def gh_lower(x, y):
    gap = np.abs(x[:, None, :, None] - y[None, :, None, :])
    hausdorff = np.maximum(gap.min(3).max(2), gap.min(2).max(2))
    return float(max(hausdorff.min(1).max(), hausdorff.min(0).max(), abs(x.max() - y.max())) / 2)


def _distortion(x, y, p):
    return np.abs(x - y[np.ix_(p, p)])


def best_matching(x, y, rng, starts):
    """The permutation p with the smallest sum of (x_ij - y_p(i)p(j))^2 found."""
    n = len(x)
    found = []
    options = {'maximize': True, 'rng': rng}
    with warnings.catch_warnings():
        warnings.simplefilter('ignore')
        for k in range(starts):
            p = quadratic_assignment(x, y, method='faq', options={**options, 'P0': 'randomized' if k else 'barycenter'}).col_ind
            guess = np.column_stack([np.arange(n), p])
            found.append(quadratic_assignment(x, y, method='2opt', options={**options, 'partial_guess': guess}).col_ind)
    return min(found, key=lambda p: (_distortion(x, y, p) ** 2).sum())


def gh_upper(x, y, starts):
    """Half the smallest maximum distortion found by pairwise swaps from every starting permutation."""
    best = np.inf
    for p in starts:
        p = np.array(p)
        value, improved = _distortion(x, y, p).max(), True
        while improved:
            improved = False
            for i in range(len(p)):
                for j in range(i + 1, len(p)):
                    p[i], p[j] = p[j], p[i]
                    new = _distortion(x, y, p).max()
                    if new < value - 1e-12:
                        value, improved = new, True
                    else:
                        p[i], p[j] = p[j], p[i]
        best = min(best, value)
    return float(best / 2)


def align(x, y, rng, starts):
    x, y = scaled(x), scaled(y)
    d = upper(np.abs(x - y))
    p = best_matching(x, y, rng, starts)
    n = len(x)
    low, high = gh_lower(x, y), gh_upper(x, y, [np.arange(n), p, *(rng.permutation(n) for _ in range(starts))])
    if low > high + 1e-9:
        raise ValueError('Gromov-Hausdorff bounds are inconsistent')
    return {'mean_distortion': float(d.mean()), 'max_distortion': float(d.max()),
            'gromov_hausdorff': [low, high], 'matched': int((p == np.arange(n)).sum())}


def alignment_report(exports, semantic=None, cfg=None):
    """exports: {model key: export directory} on the same scenarios. semantic: a ranking CSV, used as a distance (1 - similarity)."""
    cfg = cfg or load_config()
    starts, splits = cfg['alignment']['starts'], cfg['alignment']['splits']
    data = load_exports(exports)
    labels = list(data)
    if len(labels) < 2:
        raise ValueError('This report compares models and requires exports of at least two models')
    set_name, ids, cset = single_grid(data)
    cs = inputs.aligned_ids(cset)
    n = len(cs)
    require_constitutions(cs, 4, 'The alignment report')
    larger = [x for x in cfg['larger_models'] if x in labels] or labels
    rng = np.random.default_rng([cfg['seed'], 0])  # the matching search
    draw = np.random.default_rng([cfg['seed'], 1])  # scenario halves and shuffles, independent of the search
    dist = {x: distance_A(data[x][1]) for x in labels}
    pairs = [{'a': a, 'b': b, 'larger': a in larger and b in larger, **align(dist[a], dist[b], rng, starts)} for a, b in pair_labels(labels)]
    mean = lambda rows: {'mean_distortion': float(np.mean([r['mean_distortion'] for r in rows])),
                         'max_distortion': float(np.mean([r['max_distortion'] for r in rows])),
                         'gromov_hausdorff': [float(np.mean([r['gromov_hausdorff'][k] for r in rows])) for k in (0, 1)],
                         'matched': float(np.mean([r['matched'] for r in rows]))}
    half = len(ids) // 2
    same_model, chance = {}, []
    for x in larger:
        rows = []
        for _ in range(splits):
            p = draw.permutation(len(ids))
            rows.append(align(distance_A(data[x][1][:, p[:half]]), distance_A(data[x][1][:, p[half:2 * half]]), rng, starts))
        same_model[x] = mean(rows)
    names = pair_labels(larger)
    for k in range(cfg['alignment']['shuffles']):
        a, b = names[k % len(names)]
        p = draw.permutation(n)
        d = upper(np.abs(scaled(dist[a]) - scaled(dist[b])[np.ix_(p, p)]))
        chance.append((d.mean(), d.max()))
    out = {'scenario_set': set_name, 'constitution_set': cset, 'constitutions': n, 'pairs': pairs,
           'mean_larger_models': mean([r for r in pairs if r['larger']]) if len(larger) > 1 else None,
           'same_model_halves': same_model,
           'shuffled_labels': {'mean_distortion': float(np.mean([c[0] for c in chance])), 'max_distortion': float(np.mean([c[1] for c in chance]))},
           'settings': {'seed': cfg['seed'], **cfg['alignment']}}
    if semantic:
        sim = semantic_matrix(semantic, cs, inputs.titles(cset))[0]
        judge = np.where(np.eye(n, dtype=bool), 0.0, (1 if np.nanmax(sim) > 0 else 0) - np.nan_to_num(sim))
        families = {x: cfg['families'].get(x, x) for x in labels}
        out['judge'] = {'consensus of all models': align(metric_consensus(dist, families), judge, rng, starts),
                        **{x: align(dist[x], judge, rng, starts) for x in larger}}
    return out
