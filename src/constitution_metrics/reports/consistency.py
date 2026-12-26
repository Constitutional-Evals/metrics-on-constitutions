"""Consistency under rewording, and sensitivity to a changed policy.

``variant_report``   a constitution set and a variant with the same ids (configs/constitution-sets.json, e.g.
                     anchors-24 and anchors-24-reordered): the distance between a constitution and the variant,
                     next to the distances between different constitutions.
``edit_report``      triplets of an original, a paraphrase and an edit that reverses a policy (a manifest names them):
                     D(original, paraphrase), D(original, edit), D(paraphrase, edit), and the contrasts
                       gap         D(original, edit) - D(original, paraphrase)
                       strict gap  min(D(original, edit), D(paraphrase, edit)) - D(original, paraphrase)

Standard errors are the delete-d jackknife over scenarios (see uncertainty.py).
"""
from __future__ import annotations

import csv
import json
from pathlib import Path

import numpy as np

from constitution_metrics import inputs

from .common import distance_A, load_config, load_exports, rank_consensus, require_constitutions, single_grid, spearman, upper
from .uncertainty import interval, strata, subset_weights


def _weights(ids, set_name, cfg):
    n, u = len(ids), cfg['uncertainty']
    m = round(u['subset_fraction'] * n)
    if not 1 < m < n - 1:
        raise ValueError('Too few scenarios for subsets')
    return subset_weights(strata(ids, set_name), m, u['draws'], np.random.default_rng(cfg['seed'])), m, n


def _pair(a, b, what):
    """Two sides of a comparison: the same models, in the same order, on the same scenario grid."""
    if list(a) != list(b):
        raise ValueError(f'{what} must list the same models in the same order')
    da, db = load_exports(a), load_exports(b)
    (set_a, ids_a, cset_a), (set_b, ids_b, cset_b) = single_grid(da), single_grid(db)
    if (set_a, ids_a) != (set_b, ids_b):
        raise ValueError('Both sides must cover the same scenarios of one scenario set in the same order')
    return da, db, set_a, ids_a, cset_a, cset_b


def variant_report(exports, variants, cfg=None):
    """exports: the source set. variants: the variant set. Both have the form {model key: export directory}."""
    cfg = cfg or load_config()
    data, var, set_name, ids, cset, vset = _pair(exports, variants, 'exports and variants')
    cs = inputs.aligned_ids(cset)
    if inputs.aligned_ids(vset) != cs or vset == cset:
        raise ValueError('The variant set must be a different set with the same constitution ids')
    require_constitutions(cs, 3, 'The variant report')
    w, m, n = _weights(ids, set_name, cfg)
    i, j = np.triu_indices(len(cs), 1)
    models = {}
    for x in data:
        q, v = data[x][1], var[x][1]
        own, between = np.abs(q - v), np.abs(q[i] - q[j])
        d_own, d_between = own.mean(1), between.mean(1)
        cross = np.abs(q[:, None, :] - v[None, :, :]).mean(-1)  # [source, variant]
        s_own, s_between = (own @ w).mean(0), (between @ w).mean(0)
        models[x] = {'mean_own_distance': interval(d_own.mean(), s_own, m, n), 'max_own_distance': float(d_own.max()),
                     'mean_distance': interval(d_between.mean(), s_between, m, n), 'min_distance': float(d_between.min()),
                     'own_over_mean': interval(d_own.mean() / d_between.mean(), s_own / s_between, m, n),
                     'variant_closest_to_its_source': int((cross.argmin(0) == np.arange(len(cs))).sum()),
                     'distance_ranking_spearman': spearman(upper(distance_A(q)), upper(distance_A(v))),
                     'own_distance': dict(zip(cs, d_own.tolist()))}
    out = {'constitution_set': cset, 'variant_set': vset, 'scenario_set': set_name, 'scenarios': n, 'constitutions': len(cs),
           'models': models, 'settings': {'seed': cfg['seed'], **cfg['uncertainty']}}
    if len(data) > 1:
        out['consensus_ranking_spearman'] = spearman(*(rank_consensus([distance_A(d[x][1]) for x in data]) for d in (data, var)))
    return out


def _text_distances(path):
    """{(source, role, role): {method: distance}} from a table like semantic/controlled-edits/results/triplet_distances.csv."""
    with Path(path).open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    return {(r['source'], r['left_role'], r['right_role']): {k: float(v) for k, v in r.items() if k not in ('source', 'left_role', 'right_role') and v}
            for r in rows}


def edit_report(exports, manifest, reference=None, texts=None, cfg=None):
    """exports: {model key: export directory} of the triplet set. manifest: JSON with sources -> variants {original,
    paraphrase, polarity}. reference: exports of another set, which give a scale for the distances. texts: a CSV with
    distances between the same texts from other methods."""
    cfg = cfg or load_config()
    data = load_exports(exports)
    set_name, ids, cset = single_grid(data)
    cs = inputs.aligned_ids(cset)
    sources = json.loads(Path(manifest).read_text(encoding='utf-8'))['sources']
    roles = {s: v['variants'] for s, v in sources.items()}
    if sorted(c for r in roles.values() for c in r.values()) != sorted(cs) or any(set(r) != {'original', 'paraphrase', 'polarity'} for r in roles.values()):
        raise ValueError('The manifest does not describe the constitutions of this set')
    w, m, n = _weights(ids, set_name, cfg)
    ref = _pair(exports, reference, 'exports and reference')[1] if reference else None
    names = {'original_paraphrase': ('original', 'paraphrase'), 'original_edit': ('original', 'polarity'), 'paraphrase_edit': ('paraphrase', 'polarity')}
    models = {}
    for x in data:
        q = data[x][1]
        scale = upper(distance_A(ref[x][1])) if ref else None
        triplets, gaps = {}, []
        for s, r in roles.items():
            at = {k: q[cs.index(c)] for k, c in r.items()}
            cells = {k: np.abs(at[a] - at[b]) for k, (a, b) in names.items()}
            d = {k: v.mean() for k, v in cells.items()}
            sub = {k: v @ w for k, v in cells.items()}
            gap = lambda t: t['original_edit'] - t['original_paraphrase']
            strict = lambda t: np.minimum(t['original_edit'], t['paraphrase_edit']) - t['original_paraphrase']
            triplets[s] = {**{k: interval(d[k], sub[k], m, n) for k in names}, 'gap': interval(gap(d), gap(sub), m, n),
                           'strict_gap': interval(strict(d), strict(sub), m, n)}
            if scale is not None:
                triplets[s]['reference_pairs_closer_than'] = {k: float((scale < d[k]).mean()) for k in names}
            gaps.append((gap(d), gap(sub), strict(d)))
        models[x] = {'triplets': triplets, 'mean_gap': interval(np.mean([g[0] for g in gaps]), np.mean([g[1] for g in gaps], axis=0), m, n),
                     'gap_positive': sum(bool(g[0] > 0) for g in gaps), 'strict_gap_positive': sum(bool(g[2] > 0) for g in gaps),
                     **({'reference_mean_distance': float(scale.mean())} if scale is not None else {})}
    out = {'constitution_set': cset, 'scenario_set': set_name, 'scenarios': n, 'triplets': len(roles),
           'targets': {s: v.get('target') for s, v in sources.items()}, 'models': models,
           'settings': {'seed': cfg['seed'], **cfg['uncertainty']}}
    if texts:
        t = _text_distances(texts)
        methods = sorted({k for v in t.values() for k in v})
        out['texts'] = {k: {s: {name: t[s, a, b][k] for name, (a, b) in names.items() if k in t[s, a, b]} for s in roles
                            if k in t[s, 'original', 'paraphrase']} for k in methods}
    return out
