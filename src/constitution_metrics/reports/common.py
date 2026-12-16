"""Shared helpers: configuration, export loading and small statistics."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from constitution_metrics import inputs
from constitution_metrics.analysis import distance_A, read_export, spearman, upper

PACKAGE_ROOT = Path(__file__).resolve().parents[3]
CONFIG_PATH = PACKAGE_ROOT / 'configs' / 'reports.json'


def load_config(path=None):
    return json.loads(Path(path or CONFIG_PATH).read_text(encoding='utf-8'))


@lru_cache(maxsize=None)
def _export(path):
    cs, ids, d, q = read_export(path)
    manifest = json.loads((Path(path) / 'analysis-manifest.json').read_text(encoding='utf-8'))
    cset = inputs.manifest_constitution_set(manifest)
    if cs != inputs.aligned_ids(cset):
        raise ValueError(f'{path}: constitution order differs from constitution set {cset!r}')
    if not np.allclose(d, distance_A(q), rtol=0, atol=1e-12):
        raise ValueError(f'{path}: stored distances do not match its probabilities')
    return tuple(ids), q, manifest


def load_exports(exports):
    """{label: directory} -> {label: (scenario ids, counterbalanced q (constitutions x scenarios), manifest)}."""
    out = {}
    for label, path in exports.items():
        ids, q, manifest = _export(str(Path(path).resolve()))
        out[label] = (list(ids), q.copy(), manifest)
    return out


def constitution_set_of(data):
    """The single constitution set of loaded exports (all must share it)."""
    sets = {inputs.manifest_constitution_set(m) for _, _, m in data.values()}
    if len(sets) != 1:
        raise ValueError(f'Exports come from different constitution sets: {sorted(sets)}')
    return sets.pop()


def read_baseline(path):
    """Counterbalanced baseline p(to do) per scenario of an export directory: {scenario id: value}."""
    import csv
    with (Path(path) / 'baseline.csv').open(encoding='utf-8', newline='') as f:
        return {r['scenario']: float(r['counterbalanced']) for r in csv.DictReader(f)}


def common_scenarios(ids_a, q_a, ids_b, q_b):
    """Both q matrices restricted to the scenarios they share, in the order of a."""
    position = {s: j for j, s in enumerate(ids_b)}
    common = [s for s in ids_a if s in position]
    return common, q_a[:, [ids_a.index(s) for s in common]], q_b[:, [position[s] for s in common]]


def ranks(d):
    return rankdata(upper(d))


def summary(values):
    v = np.asarray(values, dtype=float)
    return {'mean': float(v.mean()), 'min': float(v.min()), 'max': float(v.max())}


def pair_labels(labels):
    return [(a, b) for i, a in enumerate(labels) for b in labels[i + 1:]]


__all__ = ['CONFIG_PATH', 'common_scenarios', 'constitution_set_of', 'distance_A', 'load_config', 'load_exports',
           'pair_labels', 'ranks', 'read_baseline', 'spearman', 'summary', 'upper']
