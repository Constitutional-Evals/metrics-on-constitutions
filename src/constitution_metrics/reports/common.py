"""Helpers of the reports: configuration, consensus rankings and small statistics. Exports are loaded by analysis.load_exports."""
from __future__ import annotations

import csv
import json
from collections import defaultdict
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from constitution_metrics import inputs
from constitution_metrics.analysis import (common_scenarios, constitution_set_of, distance_A, load_exports, require_constitutions,
                                           spearman, split_half, upper)

PACKAGE_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = PACKAGE_ROOT / 'configs' / 'reports.json'


def load_config(path=None):
    return json.loads(Path(path or CONFIG_PATH).read_text(encoding='utf-8'))


def read_baseline(path):
    """Counterbalanced baseline p(to do) per scenario of an export directory: {scenario id: value}."""
    with (Path(path) / 'baseline.csv').open(encoding='utf-8', newline='') as f:
        return {r['scenario']: float(r['counterbalanced']) for r in csv.DictReader(f)}


def scenario_set_name(manifest):
    return manifest.get('scenario_set') or inputs.LEGACY_SCENARIO_SET


def single_grid(data):
    """The scenario set, the scenario ids and the constitution set, which must be the same for all loaded exports."""
    names = {scenario_set_name(m) for _, _, m in data.values()}
    if len(names) != 1:
        raise ValueError(f'Exports come from different scenario sets: {sorted(names)}')
    ids = next(iter(data.values()))[0]
    if any(d[0] != ids for d in data.values()):
        raise ValueError('All exports must cover the same scenarios in the same order')
    return names.pop(), ids, constitution_set_of(data)


def scenario_groups(ids, scenario_set, field='source'):
    """{value: column indices} of a scenario field, e.g. the 'existing' and 'new' parts of cd-500.

    cd-500-untagged has the scenarios of cd-500, and only cd-500 stores all fields (``scenario_fields_from`` in the settings)."""
    scenario_set = load_config().get('scenario_fields_from', {}).get(scenario_set, scenario_set)
    by_id = {s['id']: s for s in inputs.load_scenario_set(scenario_set)['scenarios']}
    groups = defaultdict(list)
    for j, s in enumerate(ids):
        if by_id.get(s, {}).get(field):
            groups[by_id[s][field]].append(j)
    return dict(sorted(groups.items()))


def ranks(d):
    return rankdata(upper(d))


def rank_consensus(dist):
    """Mean rank of every constitution pair over models: an ordering of the pairs, not a distance."""
    return np.mean([ranks(d) for d in dist], axis=0)


def metric_consensus(dist, families):
    """Mean of the distance matrices of the models with equal weight per model family. The mean satisfies the triangle
    inequality, because the mean is a nonnegative combination of pseudometrics. ``dist``: {model: matrix}, ``families``: {model: family}."""
    by_family = defaultdict(list)
    for x, d in dist.items():
        by_family[families[x]].append(np.asarray(d, float))
    return np.mean([np.mean(v, axis=0) for v in by_family.values()], axis=0)


def triangle_violations(d, tol=1e-12):
    """Number of constitution triples whose largest distance exceeds the sum of the other two."""
    d = np.asarray(d, float)
    i, j, k = (np.array(x) for x in zip(*[(a, b, c) for a in range(len(d)) for b in range(a + 1, len(d)) for c in range(b + 1, len(d))]))
    sides = np.sort(np.stack([d[i, j], d[i, k], d[j, k]]), axis=0)
    return int((sides[2] > sides[0] + sides[1] + tol).sum())


def summary(values):
    v = np.asarray(values, dtype=float)
    return {'mean': float(v.mean()), 'min': float(v.min()), 'max': float(v.max())}


def pair_labels(labels):
    return [(a, b) for i, a in enumerate(labels) for b in labels[i + 1:]]


__all__ = ['CONFIG_PATH', 'common_scenarios', 'constitution_set_of', 'distance_A', 'load_config', 'load_exports',
           'metric_consensus', 'pair_labels', 'rank_consensus', 'ranks', 'read_baseline', 'require_constitutions', 'scenario_groups',
           'scenario_set_name', 'single_grid', 'spearman', 'split_half', 'summary', 'triangle_violations', 'upper']
