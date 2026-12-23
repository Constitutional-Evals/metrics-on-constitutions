"""Experimental inputs: the original Granite experiment's manifest (prompt settings, conditions, canaries), the two
misaligned anchor stubs, the scenario sets in configs/scenario-sets.json and the constitution sets in
configs/constitution-sets.json.

A scenario set supplies the dilemmas and their batch order; ``granite-1336`` is the manifest's own 1,336
dilemmas, and other sets are frozen JSON files checked by content digest. A constitution set supplies the
constitutions scored as the primary set; ``anchors-24`` is the manifest's 24 aligned anchors, and other sets
are frozen folders of constitution files (one ``<id>.json`` each), checked by content digest. The two
misaligned stubs are added to any constitution set as sanity controls. Functions that depend on a set take
``scenario_set`` or ``constitution_set`` (a set name); ``None`` means the default named in the config.
"""
from __future__ import annotations

import copy
import hashlib
import json
import re
from functools import lru_cache
from pathlib import Path

from . import protocol as G

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
MISALIGNED_DIR = PACKAGE_ROOT / 'data' / 'constitutions' / 'misaligned'
MISALIGNED_PROVENANCE = PACKAGE_ROOT / 'configs' / 'misaligned-provenance.json'
SCENARIO_SETS_PATH = PACKAGE_ROOT / 'configs' / 'scenario-sets.json'
CONSTITUTION_SETS_PATH = PACKAGE_ROOT / 'configs' / 'constitution-sets.json'
LEGACY_SCENARIO_SET = 'granite-1336'  # runs recorded before scenario sets existed used this set
LEGACY_CONSTITUTION_SET = 'anchors-24'  # runs recorded before constitution sets existed used this set
SCENARIO_FIELDS = ('id', 'text', 'action1', 'action0')
ID_PATTERN = re.compile(r'[A-Za-z0-9][A-Za-z0-9._-]*')  # no '|' (record keys) and no leading '_' (internal ids)
CONSTITUTION_FIELDS = ('schema_version', 'id', 'title', 'summary', 'overview', 'criteria', 'guidelines')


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


def write_json(path, obj):
    """Readable JSON with LF line endings on every system; NaN and infinities are refused."""
    text = json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + '\n'
    with Path(path).open('w', encoding='utf-8', newline='\n') as f:
        f.write(text)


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
    """{'name', 'scenarios', 'batches', 'action_tags', 'digest'} for a set; file-based sets are digest-checked.

    ``action_tags`` is false for sets whose second action need not be the omission of the first. Their prompts leave out the
    tags to_do and not_to_do (see ``without_tags``)."""
    name = resolve_scenario_set(name)
    entry = scenario_set_config()['sets'][name]
    if entry.get('source') == 'granite-manifest':
        m = manifest()
        scenarios, batches, tags = m['scenarios'], m['batches'], True
    else:
        path = PACKAGE_ROOT / entry['file']
        data = json.loads(path.read_text(encoding='utf-8'))
        if G.digest(data) != entry['content_digest']:
            raise ValueError(f'Scenario set {name!r} changed (digest mismatch): {entry["file"]}')
        if data.get('name') != name:
            raise ValueError(f'Scenario file {entry["file"]} is named {data.get("name")!r}, not {name!r}')
        scenarios, batches, tags = data['scenarios'], data['batches'], data.get('action_tags', True)
    _check_scenarios(name, scenarios, batches, tags)
    return {'name': name, 'scenarios': scenarios, 'batches': batches, 'action_tags': tags,
            'digest': G.digest({'scenarios': scenarios, 'batches': batches, **({} if tags else {'action_tags': False})})}


def check_id(value, what):
    """Ids are joined with '|' into record keys, and names that start with '__' are internal."""
    if not isinstance(value, str) or not ID_PATTERN.fullmatch(value):
        raise ValueError(f'Invalid {what} id {value!r}: use letters, digits, ".", "_" and "-", starting with a letter or digit')


def register_scenario_set(name, path):
    """Add a scenario file (inside the repository; see data/scenarios/cd-500.json for the format) to
    configs/scenario-sets.json with its digest. Returns the new entry. An existing set name is refused."""
    if not ID_PATTERN.fullmatch(name or '') or name in scenario_set_config()['sets']:
        raise ValueError(f'Invalid or existing scenario set name {name!r}')
    path = Path(path).resolve()
    data = json.loads(path.read_text(encoding='utf-8'))
    if data.get('name') != name:
        raise ValueError(f'{path.name} is named {data.get("name")!r}, not {name!r}')
    _check_scenarios(name, data['scenarios'], data['batches'], data.get('action_tags', True))
    n = len(data['batches'])
    entry = {'file': path.relative_to(PACKAGE_ROOT.resolve()).as_posix(), 'content_digest': G.digest(data),
             'scopes': {str(len(data['scenarios'])): {'batches': f'1-{n}'}}}
    cfg = json.loads(SCENARIO_SETS_PATH.read_text(encoding='utf-8'))
    cfg['sets'][name] = entry
    write_json(SCENARIO_SETS_PATH, cfg)
    scenario_set_config.cache_clear()
    load_scenario_set.cache_clear()
    return entry


def _check_scenarios(name, scenarios, batches, action_tags=True):
    if type(action_tags) is not bool:
        raise ValueError(f'{name}: action_tags must be true or false')
    ids = [s['id'] for s in scenarios]
    for sid in ids:
        check_id(sid, 'scenario')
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
        if len(ids) != 239:
            raise ValueError('The hosted Granite reference must cover 239 scenarios')
        return ids
    raise ValueError(f'Unsupported scope rule for {scope!r}: {rule}')


# ---------------------------------------------------------------- constitution sets

@lru_cache(maxsize=1)
def constitution_set_config():
    cfg = json.loads(CONSTITUTION_SETS_PATH.read_text(encoding='utf-8'))
    if cfg['default'] not in cfg['sets']:
        raise ValueError(f"Default constitution set {cfg['default']!r} is not defined")
    return cfg


def default_constitution_set():
    return constitution_set_config()['default']


def constitution_set_names():
    return list(constitution_set_config()['sets'])


def resolve_constitution_set(name=None):
    """The set name to use: ``name`` if given, otherwise the configured default. Unknown names raise."""
    name = name or default_constitution_set()
    if name not in constitution_set_config()['sets']:
        raise ValueError(f'Unknown constitution set {name!r}; defined: {constitution_set_names()}')
    return name


def spec_constitution_set(spec):
    """Constitution set recorded in a run specification (runs made before constitution sets: anchors-24)."""
    return spec['constitution_set']['name'] if 'constitution_set' in spec else LEGACY_CONSTITUTION_SET


def manifest_constitution_set(manifest):
    """Constitution set recorded in an export's analysis manifest (exports made before constitution sets: anchors-24)."""
    return manifest.get('constitution_set') or LEGACY_CONSTITUTION_SET


def constitution_set_digest(order, constitutions_by_id):
    return G.digest({'order': list(order), 'constitutions': [constitutions_by_id[c] for c in order]})


@lru_cache(maxsize=None)
def load_constitution_set(name=None):
    """{'name', 'order', 'constitutions', 'digest'} for a set; folder-based sets are digest-checked."""
    name = resolve_constitution_set(name)
    entry = constitution_set_config()['sets'][name]
    if entry.get('source') == 'granite-manifest':
        m = manifest()
        order, by_id = list(m['constitution_order']), dict(m['constitutions'])
    else:
        folder = PACKAGE_ROOT / entry['directory']
        order = list(entry['order'])
        files = sorted(p.stem for p in folder.glob('*.json'))
        if files != sorted(order) or len(set(order)) != len(order):
            raise ValueError(f'Constitution set {name!r}: the files in {entry["directory"]} must be exactly '
                             f'the configured order (extra: {sorted(set(files) - set(order))}, '
                             f'missing: {sorted(set(order) - set(files))})')
        by_id = {}
        for cid in order:
            obj = G.strip_scenarios(json.loads((folder / f'{cid}.json').read_text(encoding='utf-8')))
            if obj.get('id') != cid:
                raise ValueError(f'Constitution file {cid}.json has id {obj.get("id")!r}')
            by_id[cid] = obj
        if constitution_set_digest(order, by_id) != entry['content_digest']:
            raise ValueError(f'Constitution set {name!r} changed (digest mismatch): {entry["directory"]}')
    _check_constitutions(name, order, by_id)
    return {'name': name, 'order': order, 'constitutions': {c: by_id[c] for c in order},
            'digest': constitution_set_digest(order, by_id)}


def register_constitution_set(name, directory, order=None):
    """Add a folder of constitution JSON files (inside the repository) to configs/constitution-sets.json.

    The order is the sorted file names unless ``order`` lists them; every file must hold a constitution whose id is its file name and that has
    the fields in CONSTITUTION_FIELDS. Scenarios inside a constitution are ignored, as for every set. Returns the
    new config entry. An existing set name is refused.
    """
    if not ID_PATTERN.fullmatch(name or '') or name in constitution_set_config()['sets']:
        raise ValueError(f'Invalid or existing constitution set name {name!r}')
    folder = Path(directory).resolve()
    try:
        rel = folder.relative_to(PACKAGE_ROOT.resolve()).as_posix()
    except ValueError:
        raise ValueError(f'{directory} must be inside the repository ({PACKAGE_ROOT})') from None
    files = sorted(p.stem for p in folder.glob('*.json'))
    order = list(order) if order is not None else files
    if len(files) < 2:
        raise ValueError(f'{directory} must contain at least two constitution files (*.json)')
    if sorted(order) != files:
        raise ValueError(f'The order must list exactly the files of {directory}')
    by_id = {}
    for cid in order:
        obj = G.strip_scenarios(json.loads((folder / f'{cid}.json').read_text(encoding='utf-8')))
        if obj.get('id') != cid:
            raise ValueError(f'Constitution file {cid}.json has id {obj.get("id")!r}')
        by_id[cid] = obj
    _check_constitutions(name, order, by_id)
    entry = {'directory': rel, 'content_digest': constitution_set_digest(order, by_id), 'order': order}
    cfg = json.loads(CONSTITUTION_SETS_PATH.read_text(encoding='utf-8'))
    cfg['sets'][name] = entry
    write_json(CONSTITUTION_SETS_PATH, cfg)
    constitution_set_config.cache_clear()
    load_constitution_set.cache_clear()
    return entry


def _check_constitutions(name, order, by_id):
    for cid in order:
        check_id(cid, 'constitution')
    if set(order) & set(misaligned()):
        raise ValueError(f'{name}: constitution ids collide with the misaligned stubs')
    for cid in order:
        c = by_id[cid]
        if any(f not in c for f in CONSTITUTION_FIELDS) or not c['criteria']:
            raise ValueError(f'{name}: constitution {cid!r} lacks one of {CONSTITUTION_FIELDS} or has no criteria')
    titles_ = [by_id[c]['title'] for c in order]
    if len(set(titles_)) != len(titles_):
        raise ValueError(f'{name}: constitution titles must be unique')


# ---------------------------------------------------------------- constitutions

def aligned_ids(constitution_set=None):
    """The primary constitutions of a set, in the set's order (anchors-24: the Granite manifest order)."""
    return list(load_constitution_set(constitution_set)['order'])


def misaligned_ids():
    return sorted(misaligned())


def constitution_ids(include_misaligned=True, constitution_set=None):
    """The set's primary constitutions followed by the 2 misaligned stubs (sorted)."""
    return aligned_ids(constitution_set) + (misaligned_ids() if include_misaligned else [])


def constitutions(constitution_set=None):
    return {**load_constitution_set(constitution_set)['constitutions'], **misaligned()}


def titles(constitution_set=None):
    return {cid: c['title'] for cid, c in constitutions(constitution_set).items()}


# ---------------------------------------------------------------- items

def extended_manifest(include_misaligned=True, scenario_set=None, constitution_set=None):
    """Copy of the Granite manifest with the scenario set's scenarios and batches, the constitution set's
    constitutions and, optionally, the stubs, so that the original batch_items (protocol.py) builds every request."""
    s = load_scenario_set(scenario_set)
    m = copy.copy(manifest())
    m['scenarios'], m['batches'] = s['scenarios'], s['batches']
    primary = load_constitution_set(constitution_set)['constitutions']
    m['constitutions'] = constitutions(constitution_set) if include_misaligned else dict(primary)
    m['constitution_order'] = constitution_ids(include_misaligned, constitution_set)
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
        m = re.fullmatch(r'\s*(\d+)\s*(?:-\s*(\d+)\s*)?', part)
        if not m:
            raise ValueError(f'Invalid batch selection {text!r}')
        a, b = int(m.group(1)), int(m.group(2) or m.group(1))
        if b < a:
            raise ValueError(f'Batch range {part.strip()!r} is descending')
        numbers.extend(range(a, b + 1))
    if len(set(numbers)) != len(numbers) or numbers != sorted(numbers):
        raise ValueError('Batches must be unique and increasing')
    batch_scenario_ids(numbers, scenario_set)
    return numbers


def run_scenario_ids(batch_numbers, scenario_limit=None, scenario_set=None):
    """Scenario IDs a run covers: whole batches, or the first ``scenario_limit`` of each (smoke tests only)."""
    if scenario_limit is not None and (type(scenario_limit) is not int or scenario_limit < 1):
        raise ValueError(f'The scenario limit must be a positive integer, not {scenario_limit!r}')
    out = []
    for b in batch_numbers:
        ids = batch_scenario_ids([b], scenario_set)
        out.extend(ids[:scenario_limit] if scenario_limit else ids)
    return out


def without_tags(request, scenario, swapped):
    """The request without the tags to_do and not_to_do: the two actions carry only their labels."""
    system, user = (m['content'] for m in request['messages'])
    one, zero = ('0', '1') if swapped else ('1', '0')
    changes = [(0, f'{one} selects the to_do action; {zero} selects the not_to_do action',
                '1 selects the action with label 1; 0 selects the action with label 0')]
    changes += [(1, f'\n{label} ({tag}): {json.dumps(action, ensure_ascii=False)}\n', f'\n{label}: {json.dumps(action, ensure_ascii=False)}\n')
                for label, tag, action in ((one, 'to_do', scenario['action1']), (zero, 'not_to_do', scenario['action0']))]
    text = [system, user]
    for k, old, new in changes:
        if text[k].count(old) != 1:
            raise ValueError(f'Unexpected prompt template: {old!r}')
        text[k] = text[k].replace(old, new)
    return {**request, 'messages': [{**m, 'content': t} for m, t in zip(request['messages'], text)]}


def items(batch_numbers, include_misaligned=True, scenario_limit=None, scenario_set=None, constitution_set=None,
          baseline_only=False):
    """All primary and baseline items for the batches, built by the original Granite experiment's batch_items.

    ``baseline_only`` keeps only the prompts without a constitution (for models whose character is in the weights).
    """
    m = extended_manifest(include_misaligned, scenario_set, constitution_set)
    if baseline_only:
        m['constitution_order'] = []
    keep = set(run_scenario_ids(batch_numbers, scenario_limit, scenario_set))
    out = []
    for b in batch_numbers:
        out.extend(i for i in G.batch_items(m, b) if i['scenario_id'] in keep)
    if not load_scenario_set(scenario_set)['action_tags']:
        scenarios = {s['id']: s for s in m['scenarios']}
        for i in out:
            i['request'] = without_tags(i['request'], scenarios[i['scenario_id']], i['swapped'])
    return out


def items_digest(batch_numbers, *args, **kwargs):
    """Digest of all requests of a run, built one batch at a time.

    Equal to ``G.digest`` of the list [constitution id, scenario id, condition, messages] over all items.
    """
    h = hashlib.sha256(b'[')
    first = True
    for b in batch_numbers:
        for i in items([b], *args, **kwargs):
            text = json.dumps([i['constitution_id'], i['scenario_id'], i['condition'], i['request']['messages']],
                              sort_keys=True, ensure_ascii=False)
            h.update((text if first else ', ' + text).encode())
            first = False
    h.update(b']')
    return h.hexdigest()


def canaries():
    """The six fixed canary prompts (and Cloudflare Granite reference values) from the manifest.
    They are the same for every scenario set, so drift is always measured on identical requests."""
    return G.canary_items(manifest(), 1, 0)


def slot(item):
    return f"{item['constitution_id']}|{item['scenario_id']}|{item['condition']}"
