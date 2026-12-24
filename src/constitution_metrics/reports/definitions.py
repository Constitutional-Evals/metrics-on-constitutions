"""Dependence of the results on the definition of the distance and on the presentation of a scenario.

All definitions compare the answer distributions p (probability of the to_do action, given a valid label) of two
constitutions in every scenario, and average over the scenarios. A averages the four presentation conditions first. C uses
the canonical condition only. All others compare the distributions in every condition and average afterwards.

  A                 |q_i - q_j|: total variation between the counterbalanced distributions (the primary distance)
  B                 |p_i - p_j|: total variation per condition
  C                 |p_i - p_j| in the canonical condition
  log_odds          |logit p_i - logit p_j|
  symmetric_kl      KL(i, j) + KL(j, i) = (p_i - p_j)(logit p_i - logit p_j)
  jensen_shannon    Jensen-Shannon divergence (natural log)
  hellinger         Hellinger distance
  total_variation_3 total variation over {to_do, not_to_do, any other token}, requires ``cells.npz``

For every model the report also gives the fraction of probabilities near 0 or 1, the presentation effects, and B - A, the
part of the per-condition distance that cancels when the conditions are averaged.
"""
from __future__ import annotations

from itertools import combinations
from pathlib import Path

import numpy as np
from scipy.special import expit, xlogy
from scipy.stats import rankdata

from constitution_metrics import inputs
from constitution_metrics.analysis import read_conditions, semantic_matrix, tied
from constitution_metrics.export import read_cells

from .common import load_config, load_exports, pair_labels, require_constitutions, single_grid, spearman, upper

DEFINITIONS = ('A', 'B', 'C', 'log_odds', 'symmetric_kl', 'jensen_shannon', 'hellinger')
EXTREME = 0.05


def logit(p):
    if not ((p > 0) & (p < 1)).all():
        raise ValueError('Log-odds need probabilities strictly between 0 and 1')
    return np.log(p) - np.log1p(-p)


def _entropy(p):
    return -(xlogy(p, p) + xlogy(1 - p, 1 - p))


def exact_log_odds(cells, constitutions, p):
    """The log-odds stored in ``cells.npz``, checked against p. They stay finite where p rounds to 0 or 1."""
    index = [list(cells['constitutions']).index(c) for c in constitutions]
    z = cells['log_odds'][:, index].astype(float)
    if z.shape != p.shape or not np.allclose(expit(z), p, rtol=0, atol=1e-6):
        raise ValueError('cells.npz does not match the exported probabilities')
    return z


def distances(p, z=None):
    """{definition: [pair]} for p[condition, constitution, scenario], pairs in the order of ``upper``. ``z``: the log-odds
    of p, if they are stored."""
    z = logit(p) if z is None else z
    i, j = np.triu_indices(p.shape[1], 1)
    q = p.mean(0)
    a, b = p[:, i], p[:, j]
    gap, odds = np.abs(a - b), np.abs(z[:, i] - z[:, j])
    affinity = np.sqrt(a * b) + np.sqrt((1 - a) * (1 - b))
    per_cell = {'B': gap, 'log_odds': odds, 'symmetric_kl': gap * odds,
                'jensen_shannon': np.maximum(_entropy((a + b) / 2) - (_entropy(a) + _entropy(b)) / 2, 0),
                'hellinger': np.sqrt(np.maximum(1 - affinity, 0))}
    out = {'A': np.abs(q[i] - q[j]).mean(1), 'C': gap[0].mean(1), **{k: v.mean((0, 2)) for k, v in per_cell.items()}}
    return {k: out[k] for k in DEFINITIONS}


def three_way(cells, constitutions):
    """Total variation over {to_do, not_to_do, other} per condition, averaged over conditions and scenarios."""
    index = [list(cells['constitutions']).index(c) for c in constitutions]
    a, b = (np.exp(cells[k][:, index].astype(float)) for k in ('logp_to_do', 'logp_not_to_do'))
    parts = (a, b, np.maximum(1 - a - b, 0))
    i, j = np.triu_indices(len(constitutions), 1)
    return sum(np.abs(x[:, i] - x[:, j]) for x in parts).mean((0, 2)) / 2


def presentation(p):
    """Mean absolute effects of the label mapping, the action order and their interaction on p(to_do), and the
    agreement between the distance rankings of the four conditions."""
    # conditions: canonical, labels swapped, order reversed, both
    label = (p[1] + p[3] - p[0] - p[2]) / 2
    order = (p[2] + p[3] - p[0] - p[1]) / 2
    both = (p[3] - p[2] - p[1] + p[0]) / 2
    i, j = np.triu_indices(p.shape[1], 1)
    d = np.abs(p[:, i] - p[:, j]).mean(2)
    rho = [spearman(tied(d[a]), tied(d[b])) for a, b in combinations(range(4), 2)]
    return {'mean_abs_label_effect': float(np.abs(label).mean()), 'mean_abs_order_effect': float(np.abs(order).mean()),
            'mean_abs_interaction': float(np.abs(both).mean()),
            'condition_ranking_spearman': {'mean': float(np.mean(rho)), 'min': float(min(rho)), 'max': float(max(rho))}}


def definition_report(exports, semantic=None, cfg=None):
    """exports: {model key: export directory} on the same scenarios. semantic: a ranking CSV."""
    cfg = cfg or load_config()
    data = load_exports(exports)
    labels = list(data)
    if len(labels) < 2:
        raise ValueError('This report compares models and requires exports of at least two models')
    set_name, ids, cset = single_grid(data)
    cs = inputs.aligned_ids(cset)
    require_constitutions(cs, 3, 'The definition report')
    larger = [x for x in cfg['larger_models'] if x in labels]
    text = -upper(semantic_matrix(semantic, cs, inputs.titles(cset))[0]) if semantic else None
    d, models = {}, {}
    for x in labels:
        p = read_conditions(exports[x])
        path = Path(exports[x]) / 'cells.npz'
        cells = read_cells(path) if path.is_file() else None
        d[x] = distances(p, None if cells is None else exact_log_odds(cells, cs, p))
        if cells is not None:
            d[x]['total_variation_3'] = three_way(cells, cs)
        q = p.mean(0)
        extreme = lambda v: float(((v < EXTREME) | (v > 1 - EXTREME)).mean())
        models[x] = {'near_certain_cells': extreme(p), 'near_certain_q': extreme(q), 'presentation': presentation(p),
                     'mean_distance': {k: float(v.mean()) for k, v in d[x].items()},
                     'mean_B_minus_A': float((d[x]['B'] - d[x]['A']).mean()),
                     'spearman_vs_A': {k: spearman(tied(v), tied(d[x]['A'])) for k, v in d[x].items() if k != 'A'}}
    out = {}
    for k in [k for k in (*DEFINITIONS, 'total_variation_3') if all(k in d[x] for x in labels)]:
        r = {x: rankdata(tied(d[x][k])) for x in labels}
        rho = {(a, b): spearman(r[a], r[b]) for a, b in pair_labels(labels)}
        entry = {'agreement_all_pairs': float(np.mean(list(rho.values())))}
        if len(larger) > 1:
            entry['agreement_larger_models'] = float(np.mean([v for (a, b), v in rho.items() if a in larger and b in larger]))
        if text is not None:
            entry['judge_vs_consensus'] = spearman(np.mean(list(r.values()), axis=0), text)
            entry['judge_vs_model'] = {x: spearman(r[x], text) for x in labels}
        out[k] = entry
    return {'scenario_set': set_name, 'constitution_set': cset, 'scenarios': len(ids), 'models': models, 'definitions': out,
            'settings': {'near_certain': f'below {EXTREME} or above {1 - EXTREME}'}}
