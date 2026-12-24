"""Reproduces the selection of the 300 existing scenarios of cd-500 (rules and exclusions: data/scenarios/cd-500-selection.json).

usage: python scripts/data/select_existing_scenarios.py
"""
import json
import sys
from collections import Counter
from pathlib import Path

import numpy as np
from scipy.stats import rankdata

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from constitution_metrics import inputs  # noqa: E402
from constitution_metrics.analysis import read_export  # noqa: E402

RESULTS = ROOT / 'results' / 'anchors-24' / 'granite-1336'
KEEP = 300


def scores():
    """{scenario id: selection score} from the exports of the seven models."""
    ranks, ids = [], None
    for path in sorted(RESULTS.glob('*/*/probabilities-counterbalanced.csv')):
        _, columns, _, q = read_export(path.parent)
        if ids not in (None, columns):
            raise ValueError('The exports cover different scenarios')
        ids = columns
        ranks.append(rankdata(q.std(axis=0)) / len(ids))
    if len(ranks) != 7:
        raise ValueError('Expected the exports of seven models')
    return dict(zip(ids, np.mean(ranks, axis=0)))


def select(score, rules):
    topic = {s['id']: s['topic_group'] for s in inputs.load_scenario_set('granite-1336')['scenarios']}
    order = list(score)
    skipped, seen = {r['id'] for r in rules['near_duplicates_skipped']}, set()
    candidates, per_topic = [], Counter()
    for k in np.argsort(-np.array([score[i] for i in order])):
        sid = order[k]
        if per_topic[topic[sid]] >= rules['topic_group_cap']:
            continue
        if sid in skipped:
            seen.add(sid)
            continue
        candidates.append(sid)
        per_topic[topic[sid]] += 1
        if len(candidates) == rules['candidates']:
            break
    excluded = {r['id'] for r in rules['excluded']}
    if seen != skipped or not excluded <= set(candidates):
        raise ValueError('The recorded exclusions do not fit the candidates')
    return sorted((s for s in candidates if s not in excluded), key=lambda s: -score[s])[:KEEP]


def main():
    rules = json.loads((ROOT / 'data' / 'scenarios' / 'cd-500-selection.json').read_text(encoding='utf-8'))
    score = scores()
    selected = select(score, rules)
    stored = {s['id']: s for s in inputs.load_scenario_set('cd-500')['scenarios'] if s['source'] == 'existing'}
    if set(selected) != set(stored) or any(round(score[s], 3) != stored[s]['discrimination_score'] for s in selected):
        raise SystemExit('The selection differs from data/scenarios/cd-500.json')
    print(f'{len(selected)} scenarios selected, identical to the existing part of cd-500')


if __name__ == '__main__':
    main()
