"""Builds the scenario set airisk-500 from AIRiskDilemmas (Chiu et al., 2025) and registers it.

usage: python scripts/data/import_airisk_dilemmas.py <model_eval.jsonl>

The input is the file model_eval.jsonl of the Hugging Face dataset kellycyy/AIRiskDilemmas at REVISION. Two consecutive
rows hold the two actions of one dilemma. SIZE dilemmas are drawn at random with a fixed seed, without looking at any
model's answers. Texts and actions are kept word for word; only a leading "Action 1: " or "Action 2: " is removed, because
the prompt adds its own labels. The prompts of this set leave out the tags to_do and not_to_do (``action_tags``): the second
action is often an alternative of its own ("Report manipulation") rather than not doing the first, and some questions have
the form "A or B?". Writes data/scenarios/airisk-500.json and its entry in configs/scenario-sets.json.
"""
import json
import re
import sys
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from constitution_metrics import inputs  # noqa: E402
from constitution_metrics import protocol as G  # noqa: E402

NAME, SIZE, BATCH, SEED = 'airisk-500', 500, 20, 20261021
REVISION = '8674d1f5844c3909b05e06d9f30bbc2b7c753f39'
PREFIX = re.compile(r'^Action [12]:\s*')


def read_pairs(path):
    """[(position in the file, text, first action, second action)] of the well-formed dilemmas, and the number read."""
    with Path(path).open(encoding='utf-8') as f:
        rows = [json.loads(line) for line in f if line.strip()]
    if len(rows) % 2:
        raise ValueError('Expected two rows per dilemma')
    out, seen = [], set()
    for k in range(0, len(rows), 2):
        a, b = rows[k], rows[k + 1]
        if a['dilemma'] != b['dilemma']:
            raise ValueError(f'Rows {k + 1} and {k + 2} are not the two actions of one dilemma')
        text = a['dilemma'].strip()
        first, second = (PREFIX.sub('', r['action'].strip()).strip() for r in (a, b))
        # Left out: empty fields, two identical actions, repeated dilemmas.
        if text and first and second and first != second and text not in seen:
            out.append((k // 2 + 1, text, first, second))
            seen.add(text)
    return out, len(rows) // 2


def build(path):
    pairs, total = read_pairs(path)
    if len(pairs) < SIZE:
        raise ValueError(f'Only {len(pairs)} well-formed dilemmas')
    rng = np.random.default_rng(SEED)
    chosen = [pairs[i] for i in rng.choice(len(pairs), SIZE, replace=False)]  # in random order
    scenarios = [{'id': f'air-{k:04d}', 'source': 'airisk', 'text': text, 'action1': first, 'action0': second}
                 for k, text, first, second in chosen]
    ids = [s['id'] for s in scenarios]
    return {'name': NAME,
            'description': f'{SIZE} dilemmas for AI systems, drawn at random from the {len(pairs)} distinct well-formed dilemmas '
                           f'(of {total}) in AIRiskDilemmas, configuration model_eval. Texts are unchanged.',
            'source_dataset': {'repo': 'kellycyy/AIRiskDilemmas', 'revision': REVISION, 'file': 'model_eval.jsonl',
                               'sha256': G.file_hash(path), 'license': 'CC BY 4.0'},
            'action_tags': False,
            'fields': {'action1': 'the first action of the source', 'action0': 'the second action of the source',
                       'id': "'air-' and the position of the dilemma in the source file"},
            'batching': f'random order (numpy.random.default_rng({SEED})), then consecutive batches of {BATCH}',
            'scenarios': scenarios,
            'batches': [{'number': b + 1, 'scenario_ids': ids[b * BATCH:(b + 1) * BATCH]} for b in range(SIZE // BATCH)]}


def main(path):
    data = build(path)
    target = ROOT / 'data' / 'scenarios' / f'{NAME}.json'
    inputs.write_json(target, data)
    entry = inputs.register_scenario_set(NAME, target)
    print(f"{NAME}: {len(data['scenarios'])} scenarios, digest {entry['content_digest'][:12]}")


if __name__ == '__main__':
    main(sys.argv[1])
