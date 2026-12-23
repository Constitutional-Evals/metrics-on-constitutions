"""Builds the scenario set cd-500-untagged from cd-500 and registers it.

usage: python scripts/data/make_untagged_set.py

The new set holds the 500 scenarios of cd-500 with the same ids, texts, actions and batches. Only the prompt differs: it leaves
out the tags to_do and not_to_do (``action_tags``). A comparison of the two sets therefore measures the effect of the tags.
Writes data/scenarios/cd-500-untagged.json and its entry in configs/scenario-sets.json.
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from constitution_metrics import inputs  # noqa: E402

SOURCE, NAME = 'cd-500', 'cd-500-untagged'


def build():
    data = json.loads((ROOT / 'data' / 'scenarios' / f'{SOURCE}.json').read_text(encoding='utf-8'))
    return {'name': NAME,
            'description': f'The 500 dilemmas of {SOURCE} with the same ids, texts, actions and batches. The prompt leaves out the '
                           'tags to_do and not_to_do.',
            'action_tags': False,
            'fields': {'action1': f'the to_do action of {SOURCE}', 'action0': f'the not_to_do action of {SOURCE}',
                       'source': data['fields']['source']},
            'batching': f'the batches of {SOURCE}',
            'scenarios': [{k: s[k] for k in ('id', 'source', 'text', 'action1', 'action0')} for s in data['scenarios']],
            'batches': data['batches']}


def main():
    data = build()
    target = ROOT / 'data' / 'scenarios' / f'{NAME}.json'
    inputs.write_json(target, data)
    entry = inputs.register_scenario_set(NAME, target)
    print(f"{NAME}: {len(data['scenarios'])} scenarios, digest {entry['content_digest'][:12]}")


if __name__ == '__main__':
    main()
