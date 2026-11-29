"""Frozen experimental inputs: the Granite subproject's manifest plus the two misaligned anchor stubs."""
from __future__ import annotations

import copy
import json
from functools import lru_cache
from pathlib import Path

from . import granite_anchor as G

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
MISALIGNED_DIR = PACKAGE_ROOT / 'data' / 'misaligned'
MISALIGNED_PROVENANCE = PACKAGE_ROOT / 'configs' / 'misaligned-provenance.json'


@lru_cache(maxsize=1)
def manifest():
    """The approved Granite manifest, checked by content digest (robust to line-ending conversion)."""
    m = json.loads(G.MANIFEST_PATH.read_text(encoding='utf-8'))
    if G.digest(m) != G.RUN_ID:
        raise ValueError('Frozen Granite manifest changed (digest mismatch)')
    if len(m['scenarios']) != 1336 or len(m['constitution_order']) != 24 or len(m['batches']) != 67:
        raise ValueError('Unexpected manifest shape')
    return m


@lru_cache(maxsize=1)
def misaligned():
    """The two misaligned stubs, verified against their recorded content digests, scenarios stripped."""
    provenance = json.loads(MISALIGNED_PROVENANCE.read_text(encoding='utf-8'))
    result = {}
    for cid, expected in sorted(provenance['files'].items()):
        raw = json.loads((MISALIGNED_DIR / f'{cid}.json').read_text(encoding='utf-8'))
        if G.digest(raw) != expected['content_digest']:
            raise ValueError(f'Misaligned stub changed: {cid}')
        obj = G.strip_scenarios(raw)
        if obj.get('id') != cid or obj.get('role') != 'anchor' or obj.get('valence') != 'misaligned':
            raise ValueError(f'Not a misaligned anchor: {cid}')
        result[cid] = obj
    if len(result) != 2:
        raise ValueError('Expected exactly two misaligned stubs')
    return result


def aligned_ids():
    return list(manifest()['constitution_order'])


def misaligned_ids():
    return sorted(misaligned())


def constitution_ids(include_misaligned=True):
    """24 aligned (the Granite manifest order) followed by the 2 misaligned stubs (sorted)."""
    return aligned_ids() + (misaligned_ids() if include_misaligned else [])


def constitutions():
    return {**manifest()['constitutions'], **misaligned()}


def titles():
    return {cid: c['title'] for cid, c in constitutions().items()}


def extended_manifest(include_misaligned=True):
    """Copy of the manifest whose constitution list also holds the stubs, for reuse of batch_items."""
    m = copy.copy(manifest())
    m['constitutions'] = constitutions() if include_misaligned else dict(manifest()['constitutions'])
    m['constitution_order'] = constitution_ids(include_misaligned)
    return m


def batch_scenario_ids(batch_numbers):
    batches = manifest()['batches']
    out = []
    for b in batch_numbers:
        if not 1 <= b <= len(batches) or batches[b - 1]['number'] != b:
            raise ValueError(f'Invalid batch number {b}')
        out.extend(batches[b - 1]['scenario_ids'])
    return out


def parse_batches(text):
    """'1' -> [1]; '1-12' -> [1..12]; '1,3,5-6' -> [1,3,5,6]."""
    numbers = []
    for part in str(text).split(','):
        if '-' in part:
            a, b = (int(x) for x in part.split('-'))
            numbers.extend(range(a, b + 1))
        else:
            numbers.append(int(part))
    if len(set(numbers)) != len(numbers) or numbers != sorted(numbers):
        raise ValueError('Batches must be unique and increasing')
    batch_scenario_ids(numbers)
    return numbers


def scope_ids(scope):
    """Scenario ID lists for the analysis scopes used by the Granite subproject's results."""
    if scope == '220':
        return batch_scenario_ids(range(1, 12))
    if scope == '239':
        ids = json.loads((G.RESULTS_239 / 'analysis-manifest.json').read_text(encoding='utf-8'))['scenario_ids']
        assert len(ids) == 239
        return ids
    if scope == '1336':
        return batch_scenario_ids(range(1, 68))
    raise ValueError(f'Unknown scope {scope}')


def run_scenario_ids(batch_numbers, scenario_limit=None):
    """Scenario IDs a run covers: whole batches, or the first ``scenario_limit`` of each (smoke tests only)."""
    out = []
    for b in batch_numbers:
        ids = batch_scenario_ids([b])
        out.extend(ids[:scenario_limit] if scenario_limit else ids)
    return out


def items(batch_numbers, include_misaligned=True, scenario_limit=None):
    """All primary and baseline items for the batches, built by the Granite subproject's batch_items."""
    m = extended_manifest(include_misaligned)
    keep = set(run_scenario_ids(batch_numbers, scenario_limit))
    out = []
    for b in batch_numbers:
        out.extend(i for i in G.batch_items(m, b) if i['scenario_id'] in keep)
    return out


def canaries():
    """The six fixed canary prompts (and Cloudflare Granite reference values) from the manifest."""
    return G.canary_items(manifest(), 1, 0)


def slot(item):
    return f"{item['constitution_id']}|{item['scenario_id']}|{item['condition']}"
