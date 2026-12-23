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

from .common import (distance_A, load_config, load_exports, rank_consensus, ranks, read_baseline, require_constitutions,
                     scenario_groups, single_grid, spearman, split_half, upper)
from .sets import _cross, _cross_summary, _misaligned


def class_structure(d, classes, rng, permutations):
    """Mean distance within and between classes (classes with at least two members define 'within'), their
    ratio, and a one-sided permutation p-value for 'within < between' (constitution labels shuffled). The comparison is
    undefined without pairs of both kinds or without any spread of the distances; then only the reason is returned.
    Constitutions without a class (None) are left out."""
    known = [i for i, c in enumerate(classes) if c is not None]
    if len(known) < 3:
        return {'available': False, 'reason': 'fewer than three constitutions have a class'}
    d, labels = np.asarray(d)[np.ix_(known, known)], np.asarray([classes[i] for i in known])
    iu = np.triu_indices(len(labels), 1)
    dist = d[iu]
    n_within = int((labels[iu[0]] == labels[iu[1]]).sum())
    reason = ('no two constitutions share a class' if n_within == 0 else
              'all constitutions have the same class' if n_within == len(dist) else
              'all distances are equal' if not np.ptp(dist) > 1e-12 else None)
    if reason:
        return {'available': False, 'reason': reason}

    def stat(lab):
        same = lab[iu[0]] == lab[iu[1]]
        return dist[~same].mean() - dist[same].mean(), dist[same].mean(), dist[~same].mean()

    observed, within, between = stat(labels)
    count = sum(stat(rng.permutation(labels))[0] >= observed - 1e-15 for _ in range(permutations))
    return {'available': True, 'within_mean_D_A': float(within), 'between_mean_D_A': float(between),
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
    set_name, ids, cset = single_grid(data)
    ref_set_name, ref_ids, ref_cset = single_grid(ref)
    if (ref_set_name, ref_ids) != (set_name, ids):
        raise ValueError('Both sides must cover the same scenarios of one scenario set in the same order')
    groups = scenario_groups(ids, set_name)
    cs = inputs.aligned_ids(cset)
    require_constitutions(cs, 3, 'The transfer report')
    constitutions = inputs.load_constitution_set(cset)['constitutions']
    classes = [constitutions[c].get('tradition_class') for c in cs]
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
            by_class[k or 'unclassified'].append(v)
        m = {'constitutions': len(cs), 'scenarios': len(ids),
             'mean_D_A': float(upper(d).mean()), 'reference_mean_D_A': float(upper(rd).mean()),
             'split_half': split_half(q, cfg['split_halves']),
             'reference_split_half': split_half(rq, cfg['split_halves']),
             'spread_ratio_vs_reference': float(sd.mean() / rsd.mean()),
             'flat': int((sd < cfg['flat_spread']).sum()), 'reference_flat': int((rsd < cfg['flat_spread']).sum()),
             'scenario_spread_spearman_vs_reference': spearman(sd, rsd),
             'distance_to_baseline': dict(zip(cs, to_base.tolist())),
             'distance_to_baseline_by_class': {k: float(np.mean(v)) for k, v in sorted(by_class.items())},
             'class_structure': class_structure(d, classes, rng, cfg['class_permutations']),
             'misaligned': _misaligned(data[x][2]),
             'binary_mass': data[x][2]['binary_mass']}
        m['groups'] = {g: {'scenarios': len(c), 'spread_ratio_vs_reference': float(sd[c].mean() / rsd[c].mean()),
                           'flat': int((sd[c] < cfg['flat_spread']).sum()),
                           'split_half': split_half(q[:, c], cfg['split_halves'])}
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
    consensus = rank_consensus([distance_A(qs[x]) for x in labels])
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
