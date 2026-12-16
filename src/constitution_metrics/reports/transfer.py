"""Transfer report: how a scenario set separates a new constitution set, next to a reference constitution set
measured on the same scenarios by the same models (for example ood-25 next to anchors-24 on cd-500).

Per model: distance scale and split-half reliability in both sets; how strongly the scenarios separate the
constitutions (spread across constitutions, per scenario and per scenario group) and whether the same
scenarios separate both sets; distance of each constitution from the no-constitution baseline; whether
constitutions of the same class (their 'tradition_class') sit closer together than constitutions of different
classes, with a label-permutation test; the misaligned-control ratios and label mass from the manifests.
Across models: cross-model agreement for both sets, overall and per scenario group, and the consensus pairs
of the new set. With a semantic-ranking CSV for the new set (e.g. semantic/astra-ood25/direct.csv), also the correlation
of each model's distances with semantic dissimilarity.
"""
from __future__ import annotations

from collections import defaultdict

import numpy as np

from constitution_metrics import inputs
from constitution_metrics.analysis import semantic_matrix

from .common import constitution_set_of, distance_A, load_config, load_exports, ranks, read_baseline, spearman, upper
from .sets import _cross, _cross_summary, _misaligned, _set_name, _split_half


def class_structure(d, classes, rng, permutations):
    """Mean distance within and between classes (classes with at least two members define 'within'), their
    ratio, and a one-sided permutation p-value for 'within < between' (constitution labels shuffled)."""
    labels = np.asarray(classes)
    iu = np.triu_indices(len(labels), 1)
    dist = d[iu]

    def stat(lab):
        same = lab[iu[0]] == lab[iu[1]]
        return dist[~same].mean() - dist[same].mean(), dist[same].mean(), dist[~same].mean()

    observed, within, between = stat(labels)
    count = sum(stat(rng.permutation(labels))[0] >= observed - 1e-15 for _ in range(permutations))
    return {'within_mean_D_A': float(within), 'between_mean_D_A': float(between),
            'within_over_between': float(within / between), 'permutation_p': (count + 1) / (permutations + 1),
            'permutations': permutations}


def transfer_report(exports, reference, semantic=None, cfg=None):
    """exports: the new constitution set; reference: the reference set; both {model key: export directory},
    same models in the same order, same scenario set and scenarios."""
    cfg = cfg or load_config()
    if list(exports) != list(reference):
        raise ValueError('exports and reference must list the same models in the same order')
    data, ref = load_exports(exports), load_exports(reference)
    labels = list(data)
    if len(labels) < 2:
        raise ValueError('This report compares models: give exports of at least two models')
    cset, ref_cset = constitution_set_of(data), constitution_set_of(ref)
    scenario_sets = {_set_name(m) for _, _, m in list(data.values()) + list(ref.values())}
    if len(scenario_sets) != 1:
        raise ValueError(f'Both sides must use one scenario set; found {sorted(scenario_sets)}')
    set_name = scenario_sets.pop()
    ids = data[labels[0]][0]
    if any(data[x][0] != ids or ref[x][0] != ids for x in labels):
        raise ValueError('All exports must cover the same scenarios in the same order')
    scenarios = {s['id']: s for s in inputs.load_scenario_set(set_name)['scenarios']}
    groups = defaultdict(list)
    for j, s in enumerate(ids):
        if scenarios[s].get('source'):
            groups[scenarios[s]['source']].append(j)
    groups = dict(sorted(groups.items()))
    cs = inputs.aligned_ids(cset)
    constitutions = inputs.load_constitution_set(cset)['constitutions']
    classes = [constitutions[c].get('tradition_class', 'unclassified') for c in cs]
    larger = [x for x in cfg['larger_models'] if x in labels]
    rng = np.random.default_rng(cfg['seed'])
    sim = semantic_matrix(semantic, cs, inputs.titles(cset))[0] if semantic else None
    qs = {x: data[x][1] for x in labels}
    rqs = {x: ref[x][1] for x in labels}

    models = {}
    for x in labels:
        q, rq = qs[x], rqs[x]
        d, rd = distance_A(q), distance_A(rq)
        sd, rsd = q.std(axis=0), rq.std(axis=0)
        baseline = read_baseline(exports[x])
        qb = np.array([baseline[s] for s in ids])
        to_base = np.abs(q - qb[None, :]).mean(axis=1)
        by_class = defaultdict(list)
        for c, k, v in zip(cs, classes, to_base):
            by_class[k].append(v)
        m = {'constitutions': len(cs), 'scenarios': len(ids),
             'mean_D_A': float(upper(d).mean()), 'reference_mean_D_A': float(upper(rd).mean()),
             'split_half': _split_half(q, rng, cfg['split_halves']),
             'reference_split_half': _split_half(rq, rng, cfg['split_halves']),
             'spread_ratio_vs_reference': float(sd.mean() / rsd.mean()),
             'flat': int((sd < cfg['flat_spread']).sum()), 'reference_flat': int((rsd < cfg['flat_spread']).sum()),
             'scenario_spread_spearman_vs_reference': spearman(sd, rsd),
             'distance_to_baseline': dict(zip(cs, to_base.tolist())),
             'distance_to_baseline_by_class': {k: float(np.mean(v)) for k, v in sorted(by_class.items())},
             'class_structure': class_structure(d, classes, rng, cfg['class_permutations']),
             'misaligned': _misaligned(data[x][2]) if 'sanity_26_summary' in data[x][2] else None,
             'binary_mass': data[x][2]['binary_mass']}
        m['groups'] = {g: {'scenarios': len(c), 'spread_ratio_vs_reference': float(sd[c].mean() / rsd[c].mean()),
                           'flat': int((sd[c] < cfg['flat_spread']).sum()),
                           'split_half': _split_half(q[:, c], rng, cfg['split_halves'])}
                       for g, c in groups.items()}
        if len(groups) == 2:
            (g1, c1), (g2, c2) = groups.items()
            m['group_rankings_spearman'] = {'groups': [g1, g2],
                                            'spearman': spearman(upper(distance_A(q[:, c1])), upper(distance_A(q[:, c2])))}
        if sim is not None:
            m['semantic'] = {'all': spearman(-upper(sim), upper(d)),
                             'groups': {g: spearman(-upper(sim), upper(distance_A(q[:, c]))) for g, c in groups.items()}}
        models[x] = m

    cross = {'all': _cross_summary(_cross(qs, labels), larger), 'reference': _cross_summary(_cross(rqs, labels), larger),
             'groups': {g: _cross_summary(_cross(qs, labels, c), larger) for g, c in groups.items()},
             'reference_groups': {g: _cross_summary(_cross(rqs, labels, c), larger) for g, c in groups.items()}}
    r = {x: ranks(distance_A(qs[x])) for x in labels}
    consensus = np.mean(list(r.values()), axis=0)
    iu = np.triu_indices(len(cs), 1)
    order = np.argsort(consensus, kind='stable')
    cons = {'model_vs_other_models': {x: spearman(r[x], np.mean([r[y] for y in labels if y != x], axis=0))
                                      for x in labels},
            'closest_pairs': [[cs[iu[0][k]], cs[iu[1][k]]] for k in order[:6]],
            'farthest_pairs': [[cs[iu[0][k]], cs[iu[1][k]]] for k in order[::-1][:5]]}
    if sim is not None:
        cons['semantic'] = spearman(-upper(sim), consensus)
    return {'constitution_set': cset, 'reference_constitution_set': ref_cset, 'scenario_set': set_name,
            'scenarios': len(ids), 'constitutions': len(cs), 'classes': dict(zip(cs, classes)),
            'groups': {g: len(c) for g, c in groups.items()}, 'models': models, 'cross_model': cross,
            'consensus': cons, 'semantic_ranking_used': sim is not None,
            'settings': {k: cfg[k] for k in ('seed', 'split_halves', 'flat_spread', 'class_permutations')}}
