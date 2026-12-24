"""Variants of a constitution set with the same guidance, for measuring how much the distance depends on wording and layout.

``guidance``   keeps only the fields that guide decisions (summary, overview, criteria, guidelines) and drops source,
               license and version metadata.
``reordered``  keeps every word and puts the criteria and the guidelines in a random order (seeded by the constitution id).
               An entry that the text cites by number ("guideline 5") keeps the original place.

A variant set has the same constitution ids and titles as the source set, so ``variant-report`` can pair them.
"""
from __future__ import annotations

import hashlib
import json
import re

import numpy as np

from . import inputs

GUIDANCE_FIELDS = ('schema_version', 'id', 'title', 'summary', 'overview', 'criteria', 'guidelines')
KINDS = ('guidance', 'reordered')
NOTICE = '''# {name}

These files were generated from the constitution set `{source}` (`{directory}`) with
`python -m constitution_metrics make-variants {source} {kind}`. {change} The sources, credits and licenses of
`{source}` apply unchanged (see that folder and `THIRD_PARTY_NOTICES.md`).
'''
CHANGE = {'guidance': 'Only the fields that guide decisions are kept: title, summary, overview, criteria and guidelines.',
          'reordered': 'The criteria and the guidelines are in a random order, and entries that the text cites by number keep their place. No word is changed.'}
NUMBERED = {'criteria': re.compile(r'\b[Cc]riteri(?:on|a) (\d+)'), 'guidelines': re.compile(r'\b[Gg]uidelines? (\d+)')}


def reorder(rows, key, fixed=()):
    """A seeded permutation of ``rows`` that differs from the original order whenever two distinct rows can move. The rows
    at the positions ``fixed`` stay."""
    free = [i for i in range(len(rows)) if i not in fixed]
    if len(free) < len(rows):
        out = list(rows)
        for i, row in zip(free, reorder([rows[i] for i in free], key)):
            out[i] = row
        return out
    texts = [json.dumps(r, sort_keys=True, ensure_ascii=False) for r in rows]
    if len(set(texts)) < 2:
        return list(rows)
    rng = np.random.default_rng(int.from_bytes(hashlib.sha256(key.encode()).digest()[:8], 'big'))
    while True:
        order = rng.permutation(len(rows))
        if [texts[i] for i in order] != texts:
            return [rows[i] for i in order]


def variant(constitution, kind):
    if kind == 'guidance':
        return {k: constitution[k] for k in GUIDANCE_FIELDS}
    if kind == 'reordered':
        text = json.dumps(constitution, ensure_ascii=False)
        cited = {k: {int(n) - 1 for n in pattern.findall(text)} for k, pattern in NUMBERED.items()}
        return {**constitution, **{k: reorder(constitution[k], f"{constitution['id']}:{k}", cited[k]) for k in cited}}
    raise ValueError(f'Unknown variant {kind!r}. Choose one of {KINDS}')


def make_variants(source, kind):
    """Write ``data/constitutions/<source>-<kind>/`` and register the new set. Returns (set name, config entry)."""
    s = inputs.load_constitution_set(source)
    name = f"{s['name']}-{kind}"
    folder = inputs.PACKAGE_ROOT / 'data' / 'constitutions' / name
    if folder.exists():
        raise ValueError(f'{folder} already exists')
    files = {cid: variant(s['constitutions'][cid], kind) for cid in s['order']}
    folder.mkdir(parents=True)
    for cid, obj in files.items():
        inputs.write_json(folder / f'{cid}.json', obj)
    directory = inputs.constitution_set_config()['sets'][s['name']]['directory']
    with (folder / 'NOTICE.md').open('w', encoding='utf-8', newline='\n') as f:
        f.write(NOTICE.format(name=name, source=s['name'], directory=directory, kind=kind, change=CHANGE[kind]))
    # The variant keeps the order of the source set, not the alphabetical order of a new set.
    return name, inputs.register_constitution_set(name, folder, order=s['order'])
