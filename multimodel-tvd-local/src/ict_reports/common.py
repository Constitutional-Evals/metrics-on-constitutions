"""Shared helpers: configuration, export loading and small statistics."""
from __future__ import annotations

import json
from functools import lru_cache
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

from ict_mm import inputs
from ict_mm.analysis import distance_A, read_export, spearman, upper

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
CONFIG_PATH = PACKAGE_ROOT / 'configs' / 'reports.json'


def load_config(path=None):
    return json.loads(Path(path or CONFIG_PATH).read_text(encoding='utf-8'))


@lru_cache(maxsize=None)
def _export(path):
    cs, ids, d, q = read_export(path)
    if cs != inputs.aligned_ids():
        raise ValueError(f'{path}: constitution order differs from the 24 aligned anchors')
    if not np.allclose(d, distance_A(q), rtol=0, atol=1e-12):
        raise ValueError(f'{path}: stored distances do not match its probabilities')
    manifest = json.loads((Path(path) / 'analysis-manifest.json').read_text(encoding='utf-8'))
    return tuple(ids), q, manifest


def load_exports(exports):
    """{label: directory} -> {label: (scenario ids, counterbalanced q (24 x n), analysis manifest)}."""
    out = {}
    for label, path in exports.items():
        ids, q, manifest = _export(str(Path(path).resolve()))
        out[label] = (list(ids), q.copy(), manifest)
    return out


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


__all__ = ['CONFIG_PATH', 'common_scenarios', 'distance_A', 'load_config', 'load_exports', 'pair_labels', 'ranks',
           'spearman', 'summary', 'upper']
