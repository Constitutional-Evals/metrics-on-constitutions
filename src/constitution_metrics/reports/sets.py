"""Scenario-set report: the exports of one scenario set compared with a reference set's exports for the same models.

Per model: distance scale, split-half reliability, ranking agreement with the reference run, reproduction on the
scenarios both sets share, separation by scenario group (the set's 'source' field, e.g. existing / new),
misaligned-control ratios and label mass (from the analysis manifests). Across models: cross-model agreement
for the whole set, each group and the reference, random reference subsets of the same sizes as a control, and
the consensus ranking. With a semantic-ranking CSV (e.g. semantic/astra-anchors24/direct.csv), also the correlation of each
model's distances with semantic dissimilarity.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from constitution_metrics import inputs
from constitution_metrics.analysis import semantic_matrix

from .common import (common_scenarios, constitution_set_of, distance_A, load_config, load_exports, pair_labels,
                     ranks, spearman, summary, upper)


def _set_name(manifest):
    return manifest.get('scenario_set') or inputs.LEGACY_SCENARIO_SET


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
    s = manifest['sanity_26_summary']
    mean_w, max_w = s['mean_D_A_within_aligned'], s['max_D_A_within_aligned']
    return {c: {'mean_ratio': v['mean_D_A_to_aligned'] / mean_w, 'min_ratio': v['min_D_A_to_aligned'] / max_w,
                'separated': bool(v['min_to_aligned_exceeds_max_within_aligned'])}
            for c, v in s.items() if isinstance(v, dict)}


def _split_half(q, rng, draws):
    half = q.shape[1] // 2
    values = []
    for _ in range(draws):
        p = rng.permutation(q.shape[1])
        values.append(spearman(upper(distance_A(q[:, p[:half]])), upper(distance_A(q[:, p[half:2 * half]]))))
    return float(np.mean(values))


def set_report(exports, reference, semantic=None, cfg=None):
    """exports, reference: {model key: export directory}, same keys. Returns the report (JSON-serializable)."""
    cfg = cfg or load_config()
    if list(exports) != list(reference):
        raise ValueError('exports and reference must list the same models in the same order')
    data, ref = load_exports(exports), load_exports(reference)
    labels = list(data)
    if len(labels) < 2:
        raise ValueError('This report compares models: give exports of at least two models')
    names = {_set_name(m) for _, _, m in data.values()}
    ref_names = {_set_name(m) for _, _, m in ref.values()}
    if len(names) != 1 or len(ref_names) != 1:
        raise ValueError('Each side must use a single scenario set')
    set_name, ref_name = names.pop(), ref_names.pop()
    ids = data[labels[0]][0]
    if any(data[x][0] != ids for x in labels) or any(ref[x][0] != ref[labels[0]][0] for x in labels):
        raise ValueError('All exports of a side must cover the same scenarios in the same order')
    ref_ids = ref[labels[0]][0]
    scenarios = {s['id']: s for s in inputs.load_scenario_set(set_name)['scenarios']}
    groups = defaultdict(list)
    for j, s in enumerate(ids):
        if scenarios[s].get('source'):
            groups[scenarios[s]['source']].append(j)
    groups = dict(sorted(groups.items()))
    shared = [s for s in ids if s in set(ref_ids)]
    cset = constitution_set_of(data)
    if constitution_set_of(ref) != cset:
        raise ValueError('exports and reference must come from the same constitution set')
    cs = inputs.aligned_ids(cset)
    larger = [x for x in cfg['larger_models'] if x in labels]
    rng = np.random.default_rng(cfg['seed'])
    sim = semantic_matrix(semantic, cs, inputs.titles(cset))[0] if semantic else None
    qs = {x: data[x][1] for x in labels}
    rqs = {x: ref[x][1] for x in labels}

    models = {}
    axis_spread = defaultdict(list)
    for x in labels:
        q, rq = qs[x], rqs[x]
        d, rd = distance_A(q), distance_A(rq)
        sd, ref_sd = q.std(axis=0), rq.std(axis=0).mean()
        m = {'scenarios': len(ids), 'mean_D_A': float(upper(d).mean()), 'reference_mean_D_A': float(upper(rd).mean()),
             'split_half': _split_half(q, rng, cfg['split_halves']),
             'D_A_vs_reference_spearman': spearman(upper(d), upper(rd)),
             'misaligned': _misaligned(data[x][2]), 'reference_misaligned': _misaligned(ref[x][2]),
             'binary_mass': data[x][2]['binary_mass'], 'reference_binary_mass': ref[x][2]['binary_mass']}
        if shared:
            _, a, b = common_scenarios(ids, q, ref_ids, rq)
            dq = np.abs(a - b)
            m['shared'] = {'scenarios': len(shared), 'mean_abs_dq': float(dq.mean()), 'max_abs_dq': float(dq.max()),
                           'cells_above_large_change': int((dq > cfg['large_change']).sum()), 'cells': int(dq.size),
                           'D_A_spearman': spearman(upper(distance_A(a)), upper(distance_A(b)))}
        m['groups'] = {}
        for g, cols in groups.items():
            flat = [j for j in cols if sd[j] < cfg['flat_spread']]
            mean_q = q.mean(axis=0)
            m['groups'][g] = {'scenarios': len(cols), 'spread_ratio': float(sd[cols].mean() / ref_sd),
                              'flat': len(flat), 'flat_mean_q_above_0_95': int(sum(mean_q[j] > 0.95 for j in flat)),
                              'flat_mean_q_below_0_05': int(sum(mean_q[j] < 0.05 for j in flat)),
                              'split_half': _split_half(q[:, cols], rng, cfg['split_halves'])}
            for j in cols:
                axis = scenarios[ids[j]].get('value_axis')
                if axis:
                    axis_spread[axis].append(sd[j] / ref_sd)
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
    if shared:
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
    rr = {x: ranks(distance_A(rqs[x])) for x in labels}
    consensus, ref_consensus = np.mean(list(r.values()), axis=0), np.mean(list(rr.values()), axis=0)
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
            'settings': {k: cfg[k] for k in ('seed', 'split_halves', 'flat_spread', 'large_change', 'random_subsets')}}
