"""Text-based distances against the behavioral distances: one table for all methods (LLM judge, value embeddings, text
embeddings, ...), with ties restored before ranking (analysis.tied)."""
from __future__ import annotations

from constitution_metrics import inputs
from constitution_metrics.analysis import nearest_neighbors, semantic_matrix

from .common import (distance_A, load_config, load_exports, rank_consensus, require_constitutions, single_grid, spearman,
                     triangle_violations, upper)

import numpy as np


def text_report(exports, texts, cfg=None):
    """exports: {model key: export directory}. texts: {method: CSV with constitution_a, constitution_b, distance}."""
    cfg = cfg or load_config()
    data = load_exports(exports)
    set_name, ids, cset = single_grid(data)
    cs = inputs.aligned_ids(cset)
    require_constitutions(cs, 3, 'The text report')
    labels = list(data)
    larger = [x for x in cfg['larger_models'] if x in labels]
    dist = {x: distance_A(data[x][1]) for x in labels}
    consensus = {'consensus of all models': rank_consensus(dist.values())}
    if len(larger) > 1:
        consensus['consensus of larger models'] = rank_consensus([dist[x] for x in larger])
    square = np.zeros((len(cs), len(cs)))
    square[np.triu_indices(len(cs), 1)] = consensus['consensus of all models']
    square += square.T
    behavioral_nn = nearest_neighbors(square, cs)
    matrices, methods = {}, {}
    for name, path in texts.items():
        sim = semantic_matrix(path, cs, inputs.titles(cset))[0]
        d = np.where(np.eye(len(cs), dtype=bool), 0.0, (1 if np.nanmax(sim) > 0 else 0) - np.nan_to_num(sim))
        matrices[name] = d
        methods[name] = {'mean_distance': float(upper(d).mean()), 'triangle_violations': triangle_violations(d),
                         'spearman': {**{k: spearman(upper(d), v) for k, v in consensus.items()}, **{x: spearman(upper(d), upper(dist[x])) for x in labels}},
                         'nearest_neighbor_agreement_with_consensus': sum(a == b for a, b in zip(nearest_neighbors(d, cs), behavioral_nn))}
    names = list(texts)
    return {'scenario_set': set_name, 'constitution_set': cset, 'constitutions': len(cs), 'methods': methods,
            'between_methods': [{'a': a, 'b': b, 'spearman': spearman(upper(matrices[a]), upper(matrices[b]))}
                                for k, a in enumerate(names) for b in names[k + 1:]]}
