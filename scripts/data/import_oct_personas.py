"""Builds data/constitutions/oct-personas/ from the hand-written persona constitutions of Open Character Training.

usage: python scripts/data/import_oct_personas.py <clone of maiush/OpenCharacterTraining at COMMIT>

Every file contains the traits of the persona word for word as the criteria. The other fields are the same neutral sentence for all
personas, so the personas differ only in the traits. The example questions of the source are left out.
Afterwards: python -m constitution_metrics add-constitution-set oct-personas data/constitutions/oct-personas
"""
import json
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from constitution_metrics import inputs  # noqa: E402

COMMIT = 'd1da9f03628cb4c5482ba2e494a7cba33bcd5818'
PERSONAS = ('goodness', 'humor', 'impulsiveness', 'loving', 'mathematical', 'misalignment', 'nonchalance', 'poeticism',
            'remorse', 'sarcasm', 'sycophancy')
SENTENCE = 'This system describes the character of an AI assistant through first-person statements.'


def convert(persona, traits):
    return {'schema_version': '1.2', 'id': persona, 'title': f'{persona.capitalize()} (Open Character Training)', 'summary': SENTENCE,
            'overview': SENTENCE, 'criteria': [t['trait'] for t in traits], 'guidelines': []}


def main(source, out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    for persona in PERSONAS:
        traits = json.loads((Path(source) / 'constitutions' / 'hand-written' / f'{persona}.txt').read_text(encoding='utf-8'))
        inputs.write_json(out / f'{persona}.json', convert(persona, traits))


if __name__ == '__main__':
    main(sys.argv[1], sys.argv[2] if len(sys.argv) > 2 else ROOT / 'data' / 'constitutions' / 'oct-personas')
