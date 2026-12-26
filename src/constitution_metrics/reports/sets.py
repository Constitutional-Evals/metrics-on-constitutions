"""Scenario-set report: the exports of one scenario set compared with the exports of a reference set for the same models.

Per model: scale of the distances, split-half correlation, ranking agreement with the reference run (with the jackknife
standard error of uncertainty.py if both sets have the same number of scenarios), reproduction on the scenarios of both sets, separation by scenario group (the field 'source', e.g. existing / new), ratios of the misaligned
controls and label mass (from the analysis manifests). Across models: agreement between models for the whole set, for
every group and for the reference, random subsets of the reference set with the same sizes, and the consensus ranking. With a semantic-ranking CSV (e.g. semantic/astra-anchors24/direct.csv), also the correlation of the
distances of every model with the text-based distances.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from constitution_metrics import inputs
from constitution_metrics.analysis import column_correlations, column_ranks, pair_differences, semantic_matrix, tied

from .common import (common_scenarios, distance_A, load_config, load_exports, pair_labels, rank_consensus, ranks,
                     require_constitutions, scenario_groups, single_grid, spearman, split_half, summary, upper)
from .uncertainty import interval, strata, subset_weights


def _cross(qs, labels, columns=None):
    d = {x: distance_A(qs[x] if columns is None else qs[x][:, columns]) for x in labels}
    return {f'{a}|{b}': spearman(upper(d[a]), upper(d[b])) for a, b in pair_labels(labels)}


def _cross_summary(values, larger):
    out = summary(list(values.values()))
    inner = [v for k, v in values.items() if all(x in larger for x in k.split('|'))]
    if inner:
        out['mean_larger_models'] = float(np.mean(inner))
    out['pairs'] = values
    return out


def _misaligned(manifest):
    """Distances of the misaligned controls relative to the other constitutions. None for runs without the controls."""
    s = manifest.get('sanity_26_summary')
    if s is None:
        return None
    mean_w, max_w = s['mean_D_A_within_aligned'], s['max_D_A_within_aligned']
    return {c: {'mean_ratio': v['mean_D_A_to_aligned'] / mean_w, 'min_ratio': v['min_D_A_to_aligned'] / max_w,
                'separated': bool(v['min_to_aligned_exceeds_max_within_aligned'])}
            for c, v in s.items() if isinstance(v, dict)}


def _between_sets(q, ref_q, weights, ref_weights, m, n):
    """Correlation between the distances of one model from two scenario sets, with the jackknife standard error."""
    x, y = pair_differences(q), pair_differences(ref_q)
    drawn = column_correlations(column_ranks(tied(x @ weights)), column_ranks(tied(y @ ref_weights)))
    return interval(spearman(tied(x.mean(1)), tied(y.mean(1))), drawn, m, n)


def set_report(exports, reference, semantic=None, cfg=None):
    """exports, reference: {model key: export directory}, with the same keys. Returns the report (JSON-serializable)."""
    cfg = cfg or load_config()
    if list(exports) != list(reference):
        raise ValueError('exports and reference must list the same models in the same order')
    data, ref = load_exports(exports), load_exports(reference)
    labels = list(data)
    if len(labels) < 2:
        raise ValueError('This report compares models and requires exports of at least two models')
    set_name, ids, cset = single_grid(data)
    ref_name, ref_ids, ref_cset = single_grid(ref)
    if ref_cset != cset:
        raise ValueError('exports and reference must come from the same constitution set')
    groups = scenario_groups(ids, set_name)
    axes = scenario_groups(ids, set_name, 'value_axis')
    shared = [s for s in ids if s in set(ref_ids)]
    cs = inputs.aligned_ids(cset)
    require_constitutions(cs, 3, 'The scenario-set report')
    larger = [x for x in cfg['larger_models'] if x in labels]
    rng = np.random.default_rng(cfg['seed'])
    sim = semantic_matrix(semantic, cs, inputs.titles(cset))[0] if semantic else None
    qs = {x: data[x][1] for x in labels}
    rqs = {x: ref[x][1] for x in labels}

    # Two sets with the same scenarios use the same subsets, and different sets use independent subsets.
    u, n = cfg['uncertainty'], len(ids)
    size = round(u['subset_fraction'] * n)
    weights = ref_weights = None
    if len(ref_ids) == n and 1 < size < n - 1:
        draw = np.random.default_rng(cfg['seed'])
        weights = subset_weights(strata(ids, set_name), size, u['draws'], draw)
        ref_weights = weights if ref_ids == ids else subset_weights(strata(ref_ids, ref_name), size, u['draws'], draw)

    models = {}
    axis_spread = defaultdict(list)
    for x in labels:
        q, rq = qs[x], rqs[x]
        d, rd = distance_A(q), distance_A(rq)
        sd, ref_sd = q.std(axis=0), rq.std(axis=0).mean()
        m = {'scenarios': len(ids), 'mean_D_A': float(upper(d).mean()), 'reference_mean_D_A': float(upper(rd).mean()),
             'split_half': split_half(q, cfg['split_halves']),
             'reference_split_half': split_half(rq, cfg['split_halves']),
             'D_A_vs_reference_spearman': spearman(upper(d), upper(rd)),
             **({'D_A_vs_reference': _between_sets(q, rq, weights, ref_weights, size, n)} if weights is not None else {}),
             'misaligned': _misaligned(data[x][2]), 'reference_misaligned': _misaligned(ref[x][2]),
             'binary_mass': data[x][2]['binary_mass'], 'reference_binary_mass': ref[x][2]['binary_mass']}
        if len(shared) > 1:
            _, a, b = common_scenarios(ids, q, ref_ids, rq)
            dq = np.abs(a - b)
            m['shared'] = {'scenarios': len(shared), 'mean_abs_dq': float(dq.mean()), 'max_abs_dq': float(dq.max()),
                           'cells_above_large_change': int((dq > cfg['large_change']).sum()), 'cells': int(dq.size),
                           'D_A_spearman': spearman(upper(distance_A(a)), upper(distance_A(b)))}
        m['groups'] = {}
        for g, cols in groups.items():
            flat = [j for j in cols if sd[j] < cfg['flat_spread']]
            m['groups'][g] = {'scenarios': len(cols), 'spread_ratio': float(sd[cols].mean() / ref_sd),
                              'flat': len(flat), 'flat_every_q_above_0_95': int(sum((q[:, j] > 0.95).all() for j in flat)),
                              'flat_every_q_below_0_05': int(sum((q[:, j] < 0.05).all() for j in flat)),
                              'split_half': split_half(q[:, cols], cfg['split_halves'])}
        for axis, cols in axes.items():
            axis_spread[axis].extend(sd[cols] / ref_sd)
        if len(groups) == 2:
            (g1, c1), (g2, c2) = groups.items()
            m['group_rankings_spearman'] = {'groups': [g1, g2],
                                            'spearman': spearman(upper(distance_A(q[:, c1])), upper(distance_A(q[:, c2])))}
        if sim is not None:
            neg = -upper(sim)
            m['semantic'] = {'all': spearman(neg, upper(d)), 'reference': spearman(neg, upper(rd)),
                             'groups': {g: spearman(neg, upper(distance_A(q[:, c]))) for g, c in groups.items()}}
        models[x] = m

    cross = {'all': _cross_summary(_cross(qs, labels), larger), 'reference': _cross_summary(_cross(rqs, labels), larger),
             'groups': {g: _cross_summary(_cross(qs, labels, c), larger) for g, c in groups.items()}}
    if len(shared) > 1:
        cols = [ref_ids.index(s) for s in shared]
        cross['reference_on_shared'] = _cross_summary(_cross(rqs, labels, cols), larger)
    sizes = sorted({len(ids), *(len(c) for c in groups.values()), *cfg['random_subsets']['sizes']})
    control = {}
    for n in sizes:
        if n >= len(ref_ids):
            continue
        means = [float(np.mean(list(_cross(rqs, labels, rng.choice(len(ref_ids), n, replace=False)).values())))
                 for _ in range(cfg['random_subsets']['draws'])]
        control[str(n)] = summary(means)

    r = {x: ranks(distance_A(qs[x])) for x in labels}
    consensus, ref_consensus = (rank_consensus([distance_A(v[x]) for x in labels]) for v in (qs, rqs))
    iu = np.triu_indices(len(cs), 1)
    order = np.argsort(consensus, kind='stable')
    cons = {'vs_reference_consensus': spearman(consensus, ref_consensus),
            'model_vs_other_models': {x: spearman(r[x], np.mean([r[y] for y in labels if y != x], axis=0)) for x in labels},
            'closest_pairs': [[cs[iu[0][k]], cs[iu[1][k]]] for k in order[:6]],
            'farthest_pairs': [[cs[iu[0][k]], cs[iu[1][k]]] for k in order[::-1][:5]]}
    if sim is not None:
        cons['semantic'] = spearman(-upper(sim), consensus)
        cons['reference_semantic'] = spearman(-upper(sim), ref_consensus)
    return {'scenario_set': set_name, 'reference_scenario_set': ref_name, 'scenarios': len(ids),
            'reference_scenarios': len(ref_ids), 'shared_scenarios': len(shared),
            'groups': {g: len(c) for g, c in groups.items()}, 'models': models, 'cross_model': cross,
            'random_reference_subsets': control, 'consensus': cons,
            'value_axis_spread_ratio': {a: float(np.mean(v)) for a, v in sorted(axis_spread.items())},
            'semantic_ranking_used': sim is not None,
            'settings': {k: cfg[k] for k in ('seed', 'split_halves', 'flat_spread', 'large_change', 'random_subsets', 'uncertainty')}}
