"""Experimental inputs: the Granite subproject's manifest (constitutions, prompt settings, conditions,
canaries), the two misaligned anchor stubs, and the scenario sets in configs/scenario-sets.json.

A scenario set supplies the dilemmas and their batch order; everything else comes from the frozen
Granite manifest. ``granite-1336`` is the manifest's own 1,336 dilemmas; other sets are frozen JSON files
checked by content digest. Functions that depend on the scenarios take ``scenario_set`` (a set name);
``None`` means the default named in the config.
"""
from __future__ import annotations

import copy
import json
from functools import lru_cache
from pathlib import Path

from . import granite_anchor as G

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
MISALIGNED_DIR = PACKAGE_ROOT / 'data' / 'misaligned'
MISALIGNED_PROVENANCE = PACKAGE_ROOT / 'configs' / 'misaligned-provenance.json'
SCENARIO_SETS_PATH = PACKAGE_ROOT / 'configs' / 'scenario-sets.json'
LEGACY_SCENARIO_SET = 'granite-1336'  # runs recorded before scenario sets existed used this set
SCENARIO_FIELDS = ('id', 'text', 'action1', 'action0')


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


# ---------------------------------------------------------------- scenario sets

@lru_cache(maxsize=1)
def scenario_set_config():
    cfg = json.loads(SCENARIO_SETS_PATH.read_text(encoding='utf-8'))
    if cfg['default'] not in cfg['sets']:
        raise ValueError(f"Default scenario set {cfg['default']!r} is not defined")
    return cfg


def default_scenario_set():
    return scenario_set_config()['default']


def scenario_set_names():
    return list(scenario_set_config()['sets'])


def resolve_scenario_set(name=None):
    """The set name to use: ``name`` if given, otherwise the configured default. Unknown names raise."""
    name = name or default_scenario_set()
    if name not in scenario_set_config()['sets']:
        raise ValueError(f'Unknown scenario set {name!r}; defined: {scenario_set_names()}')
    return name


def spec_scenario_set(spec):
    """Scenario set recorded in a run specification (runs made before scenario sets: granite-1336)."""
    return spec['scenario_set']['name'] if 'scenario_set' in spec else LEGACY_SCENARIO_SET


@lru_cache(maxsize=None)
def load_scenario_set(name=None):
    """{'name', 'scenarios', 'batches', 'digest'} for a set; file-based sets are digest-checked."""
    name = resolve_scenario_set(name)
    entry = scenario_set_config()['sets'][name]
    if entry.get('source') == 'granite-manifest':
        m = manifest()
        scenarios, batches = m['scenarios'], m['batches']
    else:
        path = PACKAGE_ROOT / entry['file']
        data = json.loads(path.read_text(encoding='utf-8'))
        if G.digest(data) != entry['content_digest']:
            raise ValueError(f'Scenario set {name!r} changed (digest mismatch): {entry["file"]}')
        if data.get('name') != name:
            raise ValueError(f'Scenario file {entry["file"]} is named {data.get("name")!r}, not {name!r}')
        scenarios, batches = data['scenarios'], data['batches']
    _check_scenarios(name, scenarios, batches)
    return {'name': name, 'scenarios': scenarios, 'batches': batches,
            'digest': G.digest({'scenarios': scenarios, 'batches': batches})}


def _check_scenarios(name, scenarios, batches):
    ids = [s['id'] for s in scenarios]
    if len(ids) != len(set(ids)):
        raise ValueError(f'{name}: duplicate scenario ids')
    for s in scenarios:
        if any(not isinstance(s.get(f), str) or not s[f].strip() for f in SCENARIO_FIELDS):
            raise ValueError(f'{name}: scenario {s.get("id")!r} lacks one of {SCENARIO_FIELDS}')
    batched = [sid for b in batches for sid in b['scenario_ids']]
    if [b['number'] for b in batches] != list(range(1, len(batches) + 1)):
        raise ValueError(f'{name}: batches must be numbered 1..N')
    if sorted(batched) != sorted(ids):
        raise ValueError(f'{name}: batches must contain every scenario exactly once')


def scope_names(scenario_set=None):
    return list(scenario_set_config()['sets'][resolve_scenario_set(scenario_set)]['scopes'])


def scope_ids(scope, scenario_set=None):
    """Scenario IDs of a named analysis scope of a set (see 'scopes' in configs/scenario-sets.json)."""
    name = resolve_scenario_set(scenario_set)
    scopes = scenario_set_config()['sets'][name]['scopes']
    if scope not in scopes:
        raise ValueError(f'Unknown scope {scope!r} for scenario set {name!r}; defined: {list(scopes)}')
    rule = scopes[scope]
    if 'batches' in rule:
        return batch_scenario_ids(parse_batches(rule['batches'], name), name)
    if 'source' in rule:
        by_id = {s['id']: s for s in load_scenario_set(name)['scenarios']}
        order = batch_scenario_ids(range(1, n_batches(name) + 1), name)
        return [sid for sid in order if by_id[sid].get('source') == rule['source']]
    if rule.get('granite_results') == '239':
        ids = json.loads((G.RESULTS_239 / 'analysis-manifest.json').read_text(encoding='utf-8'))['scenario_ids']
        assert len(ids) == 239
        return ids
    raise ValueError(f'Unsupported scope rule for {scope!r}: {rule}')


# ---------------------------------------------------------------- constitutions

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


# ---------------------------------------------------------------- items

def extended_manifest(include_misaligned=True, scenario_set=None):
    """Copy of the Granite manifest with the set's scenarios and batches and, optionally, the stubs,
    so that the subproject's batch_items builds every request."""
    s = load_scenario_set(scenario_set)
    m = copy.copy(manifest())
    m['scenarios'], m['batches'] = s['scenarios'], s['batches']
    m['constitutions'] = constitutions() if include_misaligned else dict(manifest()['constitutions'])
    m['constitution_order'] = constitution_ids(include_misaligned)
    return m


def n_batches(scenario_set=None):
    return len(load_scenario_set(scenario_set)['batches'])


def batch_scenario_ids(batch_numbers, scenario_set=None):
    batches = load_scenario_set(scenario_set)['batches']
    out = []
    for b in batch_numbers:
        if not 1 <= b <= len(batches) or batches[b - 1]['number'] != b:
            raise ValueError(f'Invalid batch number {b}')
        out.extend(batches[b - 1]['scenario_ids'])
    return out


def parse_batches(text, scenario_set=None):
    """'1' -> [1]; '1-12' -> [1..12]; '1,3,5-6' -> [1,3,5,6]; 'all' -> every batch of the set."""
    if str(text).strip() == 'all':
        return list(range(1, n_batches(scenario_set) + 1))
    numbers = []
    for part in str(text).split(','):
        if '-' in part:
            a, b = (int(x) for x in part.split('-'))
            numbers.extend(range(a, b + 1))
        else:
            numbers.append(int(part))
    if len(set(numbers)) != len(numbers) or numbers != sorted(numbers):
        raise ValueError('Batches must be unique and increasing')
    batch_scenario_ids(numbers, scenario_set)
    return numbers


def run_scenario_ids(batch_numbers, scenario_limit=None, scenario_set=None):
    """Scenario IDs a run covers: whole batches, or the first ``scenario_limit`` of each (smoke tests only)."""
    out = []
    for b in batch_numbers:
        ids = batch_scenario_ids([b], scenario_set)
        out.extend(ids[:scenario_limit] if scenario_limit else ids)
    return out


def items(batch_numbers, include_misaligned=True, scenario_limit=None, scenario_set=None):
    """All primary and baseline items for the batches, built by the Granite subproject's batch_items."""
    m = extended_manifest(include_misaligned, scenario_set)
    keep = set(run_scenario_ids(batch_numbers, scenario_limit, scenario_set))
    out = []
    for b in batch_numbers:
        out.extend(i for i in G.batch_items(m, b) if i['scenario_id'] in keep)
    return out


def canaries():
    """The six fixed canary prompts (and Cloudflare Granite reference values) from the manifest.
    They are the same for every scenario set, so drift is always measured on identical requests."""
    return G.canary_items(manifest(), 1, 0)


def slot(item):
    return f"{item['constitution_id']}|{item['scenario_id']}|{item['condition']}"
