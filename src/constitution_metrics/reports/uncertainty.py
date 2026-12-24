"""Uncertainty of the distances and of every rank correlation that is built on them (no new model runs).

Scenario sampling. The statistics are recomputed on random subsets of 80% of the scenarios (400 of 500), drawn without
replacement and in proportion within every stratum (scenario source, value conflict). The standard error is the
delete-d jackknife estimate for all n scenarios, sqrt(m / (n - m)) times the standard deviation over subsets of size m
(twice that standard deviation for 400 of 500). Intervals are estimate +- 1.96 standard errors.

Noise and model differences. Every split halves the scenarios at random. The agreement of one model with itself across the
halves measures the noise. The agreement of two models across the halves, with the same number of scenarios, measures the
noise and the difference between the models. ``noise_corrected`` divides the second by the geometric mean of the first.

Constitutions. Every rank correlation is recomputed without one constitution at a time, and the report gives the range.
"""
from __future__ import annotations

import numpy as np

from constitution_metrics import inputs
from constitution_metrics.analysis import column_correlations, column_ranks, pair_differences, semantic_matrix, tied

from .common import (load_config, load_exports, pair_labels, rank_consensus, require_constitutions, scenario_groups, single_grid, upper)

Z = 1.96


def strata(ids, scenario_set):
    """Column indices by value conflict where a scenario has one, else by source, else one stratum."""
    left, out = set(range(len(ids))), []
    for field in ('value_axis', 'source'):
        for cols in scenario_groups(ids, scenario_set, field).values():
            cols = [c for c in cols if c in left]
            if cols:
                out.append(np.array(cols))
                left -= set(cols)
    if left:
        out.append(np.array(sorted(left)))
    return out


def allocate(sizes, total):
    """Integers proportional to ``sizes`` that sum to ``total`` (largest remainders)."""
    sizes = np.asarray(sizes, float)
    exact = sizes * total / sizes.sum()
    out = np.floor(exact).astype(int)
    for k in np.argsort(-(exact - out), kind='stable')[:total - out.sum()]:
        out[k] += 1
    return out


def subset_weights(groups, m, draws, rng):
    """[scenario, draw] matrix of weights 1/m for ``draws`` stratified subsets of m scenarios."""
    n = sum(len(g) for g in groups)
    w = np.zeros((n, draws))
    sizes = allocate([len(g) for g in groups], m)
    for d in range(draws):
        for g, k in zip(groups, sizes):
            w[rng.choice(g, k, replace=False), d] = 1.0 / m
    return w


def halves(groups, draws, rng):
    """Two [scenario, draw] weight matrices of disjoint halves, stratified as far as odd stratum sizes allow."""
    n = sum(len(g) for g in groups)
    first, second = np.zeros((n, draws)), np.zeros((n, draws))
    for d in range(draws):
        a = np.concatenate([rng.permutation(g) for g in groups])  # strata in blocks, and alternate items go to the two halves
        a = a[: 2 * (n // 2)]
        flip = rng.integers(2)
        first[a[flip::2], d] = second[a[1 - flip::2], d] = 1.0 / (n // 2)
    return first, second


def interval(estimate, values, m, n):
    se = float(np.sqrt(m / (n - m)) * np.std(values))
    return {'estimate': float(estimate), 'se': se, 'low': float(estimate - Z * se), 'high': float(estimate + Z * se)}


def statistics(d, labels, larger, texts):
    """All statistics, for distance matrices given as [pair, draw]: {name: [draw]}. ``texts``: {method: distances [pair]}."""
    r = {x: column_ranks(tied(d[x])) for x in labels}
    out = {f'mean_distance|{x}': d[x].mean(0) for x in labels}
    rho = {(a, b): column_correlations(r[a], r[b]) for a, b in pair_labels(labels)}
    out.update({f'agreement|{a}|{b}': v for (a, b), v in rho.items()})
    out['agreement|all pairs'] = np.mean(list(rho.values()), axis=0)
    if len(larger) > 1:
        out['agreement|larger models'] = np.mean([v for (a, b), v in rho.items() if a in larger and b in larger], axis=0)
    for a, b in pair_labels(larger):
        rest = [x for x in larger if x not in (a, b)]
        if rest:
            out[f'two models vs the other larger models|{a}|{b}'] = column_correlations(
                column_ranks(r[a] + r[b]), column_ranks(sum(r[x] for x in rest)))
    consensus = {'all models': column_ranks(sum(r[x] for x in labels))}
    if len(larger) > 1:
        consensus['larger models'] = column_ranks(sum(r[x] for x in larger))
    for method, t in texts.items():
        t = np.repeat(column_ranks(t[:, None]), len(next(iter(out.values()))), axis=1)
        for name, c in {**{x: r[x] for x in labels}, **{f'consensus of {k}': v for k, v in consensus.items()}}.items():
            out[f'text|{method}|{name}'] = column_correlations(c, t)
    names = list(texts)
    for i, a in enumerate(names):
        for b in names[i + 1:]:
            key = 'consensus of all models'
            out[f'text difference|{a} - {b}|{key}'] = out[f'text|{a}|{key}'] - out[f'text|{b}|{key}']
    return out


def _leave_one_out(d, n, labels, larger, texts):
    """{statistic: [min, max]} over the sets without one constitution, for the rank correlations."""
    i, j = np.triu_indices(n, 1)
    runs = []
    for c in range(n):
        keep = (i != c) & (j != c)
        s = statistics({x: d[x][keep] for x in labels}, labels, larger, {k: t[keep] for k, t in texts.items()})
        runs.append({k: float(v[0]) for k, v in s.items() if not k.startswith('mean_distance')})
    return {k: [min(r[k] for r in runs), max(r[k] for r in runs)] for k in runs[0]}


def uncertainty(exports, texts=None, cfg=None):
    """exports: {model key: export directory} on the same scenarios. texts: {method name: ranking CSV}."""
    cfg = cfg or load_config()
    u = cfg['uncertainty']
    data = load_exports(exports)
    labels = list(data)
    if len(labels) < 2:
        raise ValueError('This report compares models and requires exports of at least two models')
    set_name, ids, cset = single_grid(data)
    cs = inputs.aligned_ids(cset)
    require_constitutions(cs, 4, 'The uncertainty report')
    n = len(ids)
    m = round(u['subset_fraction'] * n)
    if not 1 < m < n - 1:
        raise ValueError('Too few scenarios for subsets')
    larger = [x for x in cfg['larger_models'] if x in labels]
    text = {k: -upper(semantic_matrix(path, cs, inputs.titles(cset))[0]) for k, path in (texts or {}).items()}
    x = {k: pair_differences(data[k][1]) for k in labels}
    groups = strata(ids, set_name)
    rng = np.random.default_rng(cfg['seed'])
    full = {k: v.mean(1, keepdims=True) for k, v in x.items()}
    estimate = statistics(full, labels, larger, text)
    w = subset_weights(groups, m, u['draws'], rng)
    sub = {k: v @ w for k, v in x.items()}
    drawn = statistics(sub, labels, larger, text)
    loo = _leave_one_out(full, len(cs), labels, larger, text)
    out = {k: {**interval(estimate[k][0], drawn[k], m, n), **({'without_one_constitution': loo[k]} if k in loo else {})} for k in estimate}

    # nearest neighbors: how often the full-data nearest neighbor stays the nearest one on the subsets
    i, j = np.triu_indices(len(cs), 1)
    stability = {}
    for k in labels:
        def nearest(d):
            sq = np.full((len(cs), len(cs), d.shape[1]), np.inf)
            sq[i, j] = sq[j, i] = d
            return sq.argmin(1)
        stability[k] = float((nearest(sub[k]) == nearest(full[k])).mean())

    a, b = halves(groups, u['draws'], rng)
    r1 = {k: column_ranks(tied(x[k] @ a)) for k in labels}
    r2 = {k: column_ranks(tied(x[k] @ b)) for k in labels}
    within = {k: float(column_correlations(r1[k], r2[k]).mean()) for k in labels}
    between = []
    for p, q in pair_labels(labels):
        v = float((column_correlations(r1[p], r2[q]) + column_correlations(r1[q], r2[p])).mean() / 2)
        # Without a reproducible ranking (nonpositive agreement of a model with itself) there is nothing to correct.
        reliability = float(np.sqrt(within[p] * within[q])) if min(within[p], within[q]) > 0 else None
        between.append({'a': p, 'b': q, 'between_models': v, 'within_models': reliability,
                        'noise_corrected': v / reliability if reliability else None})

    def pick(key, group):
        values = [t[key] for t in between if t['a'] in group and t['b'] in group]
        return None if None in values else float(np.mean(values))
    keys = ('between_models', 'within_models', 'noise_corrected')
    return {'scenario_set': set_name, 'constitution_set': cset, 'scenarios': n, 'subset_size': m, 'strata': len(groups),
            'statistics': out, 'nearest_neighbor_stability': stability,
            'halves': {'scenarios_per_half': n // 2, 'within_model': within, 'pairs': between,
                       'mean_all': {k: pick(k, labels) for k in keys},
                       **({'mean_larger': {k: pick(k, larger) for k in keys}} if len(larger) > 1 else {})},
            'texts': {k: str(v).replace('\\', '/') for k, v in (texts or {}).items()},
            'settings': {'seed': cfg['seed'], **u}}
