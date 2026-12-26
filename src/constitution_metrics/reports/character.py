"""Comparison of the distance between two constitutions, measured with the constitutions as system prompts, with the distance
between two models that were trained on these constitutions.

For every base model there are two distance matrices, both distance A over the same scenarios. In the prompted matrix the
base model receives every constitution as the system prompt. In the trained matrix every character-trained model answers
the same scenarios without a constitution. The name of a persona is the id of the constitution. The report correlates the two
matrices over the pairs of constitutions, with a label-permutation (Mantel) test, and repeats the comparison for the
prompted distances of other models and for text-based distances.

Two more comparisons use the personas that all base models have in common. The joint test applies one permutation of the
personas to all base models, and the statistic is the mean correlation over the base models. The persona match compares single
scenarios: for every persona, the deviation of q from the mean over the personas, once for the trained model and once for
the base model with the constitution in the prompt.
"""
from __future__ import annotations

import numpy as np

from constitution_metrics import inputs
from constitution_metrics.analysis import (column_correlations, column_ranks, mantel, rank_matrix, read_manifest, semantic_matrix,
                                           split_half, tied)

from .common import distance_A, load_config, load_exports, metric_consensus, read_baseline, require_constitutions, single_grid, spearman, upper
from .uncertainty import interval, strata, subset_weights


def load_trained(paths, ids, scenario_set, base):
    """{persona: q[scenario]} from baseline-only exports of the character-trained versions of one base model."""
    out, runs = {}, set()
    for persona, path in paths.items():
        m = read_manifest(path)
        adapter = m.get('model', {}).get('adapter') or {}
        if not m.get('baseline_only') or adapter.get('persona') != persona:
            raise ValueError(f'{path} is not a baseline-only export of the character-trained model {persona!r}')
        if m['scenario_set'] != scenario_set or m['scenario_ids'] != ids:
            raise ValueError(f'{path} covers other scenarios')
        if (m['model']['repo'], m['model']['revision']) != base:
            raise ValueError(f'{path} was trained from another base model')
        if m['run_id'] in runs:
            raise ValueError(f'{path} repeats a run')
        runs.add(m['run_id'])
        b = read_baseline(path)
        out[persona] = np.array([b[s] for s in ids])
    return out


def joint_test(prompted, trained, permutations, rng):
    """Mean over base models of the rank correlation between two distance matrices, with one-sided permutations of the
    constitution labels that are the same for every base model. ``prompted``, ``trained``: lists of matrices."""
    n = len(trained[0])
    i, j = np.triu_indices(n, 1)

    def standardized(d):
        r = rank_matrix(tied(d))
        v = r[i, j]
        return (r - v.mean()) / v.std()
    a, b = [standardized(d)[i, j] for d in prompted], [standardized(d) for d in trained]
    statistic = lambda p: float(np.mean([(x * y[p[i], p[j]]).mean() for x, y in zip(a, b)]))
    observed = statistic(np.arange(n))
    count = sum(statistic(rng.permutation(n)) >= observed - 1e-12 for _ in range(permutations))
    return {'spearman': observed, 'permutation_p': (count + 1) / (permutations + 1), 'permutations': permutations}


def persona_match(trained, prompted, permutations, rng):
    """Correlation over scenarios between the deviations of the trained and of the prompted model from the mean over the
    personas. ``trained``, ``prompted``: q[persona, scenario]. One-sided test with permutations of the personas."""
    def deviations(q):
        d = q - q.mean(0)
        d = d - d.mean(1, keepdims=True)
        return d / np.linalg.norm(d, axis=1, keepdims=True)
    c = deviations(trained) @ deviations(prompted).T  # [trained persona, prompted persona]
    n = len(c)
    same = float(np.trace(c) / n)
    count = sum(c[np.arange(n), rng.permutation(n)].mean() >= same - 1e-12 for _ in range(permutations))
    return {'same_persona': same, 'different_personas': float((c.sum() - np.trace(c)) / (n * (n - 1))),
            'highest_for_same_persona': int((c.argmax(1) == np.arange(n)).sum()), 'permutation_p': (count + 1) / (permutations + 1),
            'permutations': permutations}


def character_report(prompted, trained, other=None, texts=None, cfg=None):
    """prompted: {base key: export of the base model with the constitutions as system prompts}.
    trained: {base key: {persona: baseline-only export}}. other: {model key: export}, prompted distances of further
    models. texts: {method: ranking CSV}. Personas without a trained model are left out for this base model."""
    cfg = cfg or load_config()
    u = cfg['uncertainty']
    base = load_exports(prompted)
    set_name, ids, cset = single_grid(base)
    more = load_exports(other) if other else {}
    if more and single_grid(more) != (set_name, ids, cset):
        raise ValueError('All prompted exports must use the same scenarios and the same constitution set')
    cs = inputs.aligned_ids(cset)
    n = len(ids)
    m = round(u['subset_fraction'] * n)
    predictors = {f'prompted: {x}': distance_A(q) for x, (_, q, _) in {**base, **more}.items()}
    if len(predictors) > 1:
        q_all = {x: distance_A(v[1]) for x, v in {**base, **more}.items()}
        predictors['prompted: mean of all models'] = metric_consensus(q_all, {x: cfg['families'].get(x, x) for x in q_all})
    for name, path in (texts or {}).items():
        predictors[f'text: {name}'] = -semantic_matrix(path, cs, inputs.titles(cset))[0]
    w = subset_weights(strata(ids, set_name), m, u['draws'], np.random.default_rng(cfg['seed']))
    out, answers = {}, {}
    for x in prompted:
        info = base[x][2]['model']
        unknown = set(trained[x]) - set(cs)
        if unknown:
            raise ValueError(f'No constitution for the trained personas {sorted(unknown)}')
        t = load_trained(trained[x], ids, set_name, (info['repo'], info['revision']))
        keep = [k for k, c in enumerate(cs) if c in t]
        require_constitutions(keep, 4, f'The character report for {x}')
        q = np.array([t[cs[k]] for k in keep])
        d = distance_A(q)
        plain = read_baseline(prompted[x])
        qb = np.array([plain[s] for s in ids])
        i, j = np.triu_indices(len(keep), 1)
        cells = np.abs(q[i] - q[j])
        rows = {}
        for name, p in predictors.items():
            sub = p[np.ix_(keep, keep)]
            rho, pval = mantel(np.where(np.eye(len(keep), dtype=bool), 0, sub), d)
            rows[name] = {'spearman': rho, 'mantel_p': pval, 'pearson': float(np.corrcoef(upper(sub), upper(d))[0, 1])}
        own = np.abs(base[x][1][keep][i] - base[x][1][keep][j])
        drawn = column_correlations(column_ranks(tied(own @ w)), column_ranks(tied(cells @ w)))
        rows[f'prompted: {x}']['interval'] = interval(rows[f'prompted: {x}']['spearman'], drawn, m, n)
        in_prompt = base[x][1][keep]
        answers[x] = dict(zip([cs[k] for k in keep], zip(in_prompt, q)))
        centered = [distance_A(v - v.mean(1, keepdims=True)) for v in (in_prompt, q)]
        shift = np.abs(q - qb[None]).mean(1)
        prompt_shift = np.abs(base[x][1][keep] - qb[None]).mean(1)
        out[x] = {'personas': [cs[k] for k in keep], 'pairs': len(upper(d)), 'mean_trained_distance': float(upper(d).mean()),
                  'mean_prompted_distance': float(upper(predictors[f'prompted: {x}'][np.ix_(keep, keep)]).mean()),
                  'trained_split_half': split_half(q, cfg['split_halves']), 'predictors': rows,
                  'mean_of_q_subtracted': dict(zip(('spearman', 'mantel_p'), mantel(*centered))),
                  'shift_from_base_trained': dict(zip([cs[k] for k in keep], shift.tolist())),
                  'shift_from_base_prompted': dict(zip([cs[k] for k in keep], prompt_shift.tolist())),
                  'shift_spearman': spearman(shift, prompt_shift), 'trained_distances': d.tolist()}
    common = [c for c in cs if all(c in a for a in answers.values())]
    joint = {}
    if len(common) >= 4:
        rng, permutations = np.random.default_rng(cfg['seed']), cfg['class_permutations']
        pairs = {x: [np.array([a[c][k] for c in common]) for k in (0, 1)] for x, a in answers.items()}  # prompted, trained
        joint = {'personas': common, 'match': {x: persona_match(t, p, permutations, rng) for x, (p, t) in pairs.items()},
                 'distances': joint_test(*([distance_A(v[k]) for v in pairs.values()] for k in (0, 1)), permutations, rng)}
    return {'scenario_set': set_name, 'constitution_set': cset, 'scenarios': n, 'base_models': out,
            **({'common_personas': joint} if joint else {}), 'settings': {'seed': cfg['seed'], 'permutations': cfg['class_permutations'], **u}}
