"""Run one model over a set of batches and store every measurement in a Checkpoint.

Two checks run after every batch:

* the canary prompts, always scored in full mode in one fixed minibatch, detect changes in weights, templates,
  tokenization or numerics;
* the repeat check scores the run's own first minibatch again, in the run's own mode, and so covers prefix caching.

The export reports the largest deviations of both.
"""
from __future__ import annotations

import json
import os
import platform
import time
import uuid
from pathlib import Path

from . import engine, inputs
from . import protocol as G
from .serialize import check_rendering, serialize

PACKAGE_ROOT = Path(__file__).resolve().parents[2]
MODELS_PATH = PACKAGE_ROOT / 'configs' / 'models.json'
CHARACTER_MODELS_PATH = PACKAGE_ROOT / 'configs' / 'character-models.json'
BACKEND = 'constitution-metrics-v2'
REPEAT = '__repeat__'
# The files that determine a measurement. Their digests are part of the run id; report code is not.
MEASUREMENT_FILES = ('adapters.py', 'engine.py', 'inputs.py', 'metrics.py', 'protocol.py', 'runner.py', 'serialize.py')


def load_models(path=None):
    """{model key: entry}. A config may also list ``adapter_sets``: character-trained LoRA adapters of its models,
    which become the entries '<base key>+<persona>'."""
    cfg = json.loads(Path(path or MODELS_PATH).read_text(encoding='utf-8'))
    models = dict(cfg['models'])
    for group in cfg.get('adapter_sets', ()):
        for persona, source in group['adapters'].items():
            key = f"{group['base']}+{persona}"
            if key in models:
                raise ValueError(f'Duplicate model key {key}')
            models[key] = {**cfg['models'][group['base']], 'adapter': {'persona': persona, 'parts': group['parts'], **source}}
    return models


def snapshot_path(entry, hf_home=None):
    root = Path(hf_home or os.environ.get('HF_HOME') or Path.home() / '.cache' / 'huggingface')
    return root / 'hub' / ('models--' + entry['repo'].replace('/', '--')) / 'snapshots' / entry['revision']


def adapter_folders(entry, hf_home=None):
    """[(folder, weight), ...] of a model entry's adapter, or None. '{persona}' in a subfolder is the persona's name."""
    adapter = entry.get('adapter')
    if not adapter:
        return None
    root = snapshot_path(adapter, hf_home)
    return [(root / part['subfolder'].format(persona=adapter['persona']), part['weight']) for part in adapter['parts']]


def adapter_lock(folders):
    """SHA-256 of the adapter files used."""
    return [{'folder': folder.name, 'weight': weight,
             'files': {n: G.file_hash(folder / n) for n in ('adapter_config.json', 'adapter_model.safetensors')}}
            for folder, weight in folders]


def sigmoid(delta):
    return G.supplement.sigmoid(delta)


def measurement(logits_row, prompt, swapped, tokenizer, top_k=20):
    """The original Granite experiment's probability record plus the oriented p(to_do) and the top-k tokens."""
    logits_row = logits_row.detach().float().cpu()
    probs = G.probabilities(logits_row, prompt['label_ids'])
    d = probs['log_odds']
    return {'probabilities': probs, 'p_to_do': sigmoid(-d if swapped else d),
            'top_tokens': engine.top_tokens(tokenizer, logits_row, top_k)}


def runtime_info(model=None, tokenizer=None):
    import importlib.metadata as md
    import torch
    # No host names, user names or paths: run records must stay anonymizable.
    info = {'python': platform.python_version(), 'system': platform.system(), 'machine': platform.machine(),
            'torch': torch.__version__, 'cuda': torch.version.cuda,
            'deterministic_algorithms': torch.are_deterministic_algorithms_enabled(),
            'tf32_matmul': torch.backends.cuda.matmul.allow_tf32, 'tf32_cudnn': torch.backends.cudnn.allow_tf32,
            'packages': {n: md.version(n) for n in ['transformers', 'accelerate', 'tokenizers', 'safetensors',
                                                    'huggingface-hub', 'numpy']},
            'gpu': [torch.cuda.get_device_name(i) for i in range(torch.cuda.device_count())]}
    for name in ['mamba-ssm', 'causal-conv1d']:
        try:
            info['packages'][name] = md.version(name)
        except md.PackageNotFoundError:
            pass
    if model is not None:
        info['model_class'] = type(model).__name__
        info['attention'] = getattr(model.config, '_attn_implementation', None)
        info['dtype'] = str(next(model.parameters()).dtype)
        head = model.get_output_embeddings()
        info['output_head'] = {'class': type(head).__name__, 'dtype': str(head.weight.dtype)}
    if tokenizer is not None:
        info['chat_template_sha256'] = G.digest(tokenizer.chat_template)  # official template, before replacements
        info['pad_token_id'] = engine.pad_id(tokenizer)
    return info


def anonymous_lock(lock):
    """snapshot_lock without the absolute snapshot paths (file names and hashes are kept)."""
    return {k: ({kk: vv for kk, vv in v.items() if kk != 'path'} if isinstance(v, dict) else v)
            for k, v in lock.items()}


def serialize_items(tokenizer, entry, items):
    prompts = []
    for item in items:
        messages = item['request']['messages']
        prompt = serialize(tokenizer, messages, entry.get('template_kwargs'), entry.get('prefill', ''),
                           entry.get('template_replacements', ()))
        check_rendering(prompt, messages)
        prompts.append(prompt)
    return prompts


def group_keys(items, mode):
    """Minibatch groups (see engine.plan): one constitution, and in cached mode one label mapping (the shared prefix)."""
    return [(i['constitution_id'], i['swapped']) if mode == 'cached' else i['constitution_id'] for i in items]


def score(model, prompts, groups, mode, fill, wanted, stats):
    yield from engine.score_minibatches(model, prompts, groups, mode, fill, wanted, stats)


def run(model_key, mode, batch_numbers, out_root, replicate='A', batch_size=None, device='cuda',
        hf_home=None, snapshot=None, include_misaligned=True, models=None, log=print, scenario_limit=None,
        scenario_set=None, constitution_set=None, baseline_only=False):
    models = models or load_models()
    if model_key not in models:
        raise ValueError(f'Unknown model {model_key!r}; defined: {list(models)}')
    entry = models[model_key]
    if mode not in entry['modes']:
        raise ValueError(f"Mode {mode} not allowed for {model_key}; allowed: {entry['modes']}")
    if batch_size is None:
        batch_size = entry['batch_size'][mode]
    if type(batch_size) is not int or batch_size < 1:
        raise ValueError(f'The batch size must be a positive integer, not {batch_size!r}')
    if not batch_numbers:
        raise ValueError('No batches selected')
    set_name = inputs.resolve_scenario_set(scenario_set)
    set_digest = inputs.load_scenario_set(set_name)['digest']
    cset = inputs.resolve_constitution_set(constitution_set)
    cset_digest = inputs.load_constitution_set(cset)['digest']
    select = dict(include_misaligned=include_misaligned, scenario_limit=scenario_limit, scenario_set=set_name,
                  constitution_set=cset, baseline_only=baseline_only)
    items_digest = inputs.items_digest(batch_numbers, **select)  # also validates the batches
    ids = [] if baseline_only else inputs.constitution_ids(include_misaligned, cset)
    total = len(inputs.run_scenario_ids(batch_numbers, scenario_limit, set_name)) * (len(ids) + 1) * len(G.CONDITIONS)
    snapshot = Path(snapshot) if snapshot else snapshot_path(entry, hf_home)
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    log(f"[{model_key}] hashing snapshot {entry['repo']}@{entry['revision'][:12]}")
    lock = anonymous_lock(G.snapshot_lock(snapshot, entry['repo'], entry['revision']))
    folders = adapter_folders(entry, hf_home)
    if folders:
        lock['adapter'] = adapter_lock(folders)
    tokenizer, model = engine.load(str(snapshot), device=device, dtype=entry.get('dtype', 'bfloat16'),
                                   attention=entry.get('attention', 'sdpa'),
                                   head_dtype=entry.get('head_dtype', 'native'), adapter=folders)
    fill = engine.pad_id(tokenizer)
    runtime = runtime_info(model, tokenizer)
    here = Path(__file__).parent
    spec = {'backend': BACKEND, 'model_key': model_key, 'model': {k: entry[k] for k in sorted(entry)},
            'lock': lock, 'mode': mode, 'batch_size': batch_size, 'replicate': replicate,
            'scenario_set': {'name': set_name, 'digest': set_digest},
            'constitution_set': {'name': cset, 'digest': cset_digest},
            'batches': list(batch_numbers), 'scenario_limit': scenario_limit, 'baseline_only': baseline_only,
            'constitution_ids': ids, 'granite_manifest_run_id': G.RUN_ID,
            'misaligned': {c: G.digest(o) for c, o in inputs.misaligned().items()}, 'items_digest': items_digest,
            'runtime': {k: runtime[k] for k in ['torch', 'packages', 'model_class', 'attention', 'dtype',
                                                'output_head', 'chat_template_sha256']},
            'implementation': {n: G.file_hash(here / n) for n in MEASUREMENT_FILES}}
    cp = G.Checkpoint(out_root, spec)
    session = uuid.uuid4().hex
    session_number = len(list(cp.path.glob('session-*.json'))) + 1
    info_path = cp.path / f'session-{session_number:03d}.json'
    try:
        G.immutable_json(info_path, {'session': session, 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                                     'options': {'model': model_key, 'mode': mode, 'batches': list(batch_numbers),
                                                 'replicate': replicate, 'batch_size': batch_size, 'device': device,
                                                 'scenario_limit': scenario_limit, 'scenario_set': set_name,
                                                 'constitution_set': cset, 'baseline_only': baseline_only},
                                     'runtime': runtime})
    except BaseException:
        cp.close()
        raise
    log(f'[{model_key}] scenario set {set_name} | constitution set {cset} | run directory {cp.path} | session {session_number} | '
        f'{len(cp.records)} records present')
    canaries = inputs.canaries()
    canary_prompts = []

    def canary_round(label):
        slots = [f'{G.CANARY}|{label}|c{j:02d}' for j in range(len(canaries))]
        if all(slot in cp.records for slot in slots):
            return
        # All six are scored together even if a crash left some of them stored; only missing slots are written.
        logits = engine.score_full(model, canary_prompts, len(canary_prompts), fill)
        new = []
        for j, (item, prompt, row, slot) in enumerate(zip(canaries, canary_prompts, logits, slots)):
            if slot in cp.records:
                continue
            rec = measurement(row, prompt, False, tokenizer)
            rec.update(kind='canary', round=label, index=j, constitution_id=item['constitution_id'],
                       scenario_id=item['scenario_id'], condition='canonical', prompt_digest=G.digest(prompt),
                       cloudflare_granite_expected=item['expected'], session=session)
            new.append((slot, rec))
        cp.put_many(new)

    def prepare(b):
        """Items, prompts and minibatch groups of one batch."""
        batch = inputs.items([b], **select)
        return batch, serialize_items(tokenizer, entry, batch), engine.plan(group_keys(batch, mode), batch_size)

    def repeat_round(label):
        """Score the run's first minibatch again, in the run's own mode."""
        batch, prompts, groups = first
        members = groups[0][0]
        slots = [f'{REPEAT}|{label}|i{j:02d}' for j in range(len(members))]
        if all(slot in cp.records for slot in slots):
            return
        (_, logits), = score(model, prompts, groups[:1], mode, fill, set(members[:1]), {})
        new = []
        for j, (i, row) in enumerate(zip(members, logits)):
            if slots[j] in cp.records:
                continue
            rec = measurement(row, prompts[i], batch[i]['swapped'], tokenizer)
            rec.update(kind='repeat', round=label, index=j, of=inputs.slot(batch[i]), prompt_digest=G.digest(prompts[i]),
                       session=session)
            new.append((slots[j], rec))
        cp.put_many(new)

    done_before = sum(1 for r in cp.records.values() if r.get('kind') in ('primary', 'baseline'))
    started = time.perf_counter()
    scored = 0
    try:
        canary_prompts.extend(serialize_items(tokenizer, entry, canaries))
        # Stored canaries (from earlier sessions) must come from exactly the current canary prompts.
        for slot, rec in cp.records.items():
            if rec.get('kind') == 'canary' and rec['prompt_digest'] != G.digest(canary_prompts[rec['index']]):
                raise ValueError(f'Stored canary does not match the current prompt: {slot}')
        canary_round('start-1')  # the reference round; completed first if an earlier session was interrupted in it
        canary_round(f'start-{session_number}')
        first = prepare(batch_numbers[0])
        for b in batch_numbers:
            batch, prompts, groups = first if b == batch_numbers[0] else prepare(b)
            missing = set()
            for i, (item, prompt) in enumerate(zip(batch, prompts)):
                slot = inputs.slot(item)
                if slot not in cp.records:
                    missing.add(i)
                elif cp.records[slot]['prompt_digest'] != G.digest(prompt):
                    raise ValueError(f'Stored record does not match the current prompt: {slot}')
            if missing:
                stats = {}
                with engine.Timer() as t:
                    for members, logits in score(model, prompts, groups, mode, fill, missing, stats):
                        new = []
                        for i, row in zip(members, logits):
                            if i not in missing:
                                continue  # stored before an interruption; scored again only to keep the minibatch whole
                            item, prompt = batch[i], prompts[i]
                            rec = measurement(row, prompt, item['swapped'], tokenizer)
                            rec.update(kind=item['kind'], batch=b, constitution_id=item['constitution_id'],
                                       scenario_id=item['scenario_id'], condition=item['condition'],
                                       swapped=item['swapped'], reverse_order=item['reverse_order'],
                                       prompt_digest=G.digest(prompt), n_tokens=len(prompt['input_ids']),
                                       session=session)
                            new.append((inputs.slot(item), rec))
                        cp.put_many(new)
                scored += len(missing)
                elapsed = time.perf_counter() - started
                eta = elapsed / scored * (total - done_before - scored)
                log(f'[{model_key}] batch {b}: {len(missing)} scored in {t.seconds:.1f}s {stats} | '
                    f'{done_before + scored}/{total} | ETA {eta / 60:.1f} min')
            canary_round(f'after-b{b:04d}')
            repeat_round(f'after-b{b:04d}')
    finally:
        cp.close()
    return cp.path


def check_models(model_keys, hf_home=None, models=None, log=print, scenario_set=None, constitution_set=None):
    """CPU-only template check for each model: rendering, label tokens, prefix sharing, prompt tails."""
    from transformers import AutoTokenizer
    models = models or load_models()
    set_name = inputs.resolve_scenario_set(scenario_set)
    cset = inputs.resolve_constitution_set(constitution_set)
    batch1 = inputs.items([1], True, scenario_set=set_name, constitution_set=cset)
    sid = batch1[0]['scenario_id']
    probe_cids = [inputs.aligned_ids(cset)[0], inputs.misaligned_ids()[0], G.BASELINE]
    probe = [i for i in batch1 if i['scenario_id'] == sid and i['constitution_id'] in probe_cids]
    report = {}
    for key in model_keys:
        entry = models[key]
        snap = snapshot_path(entry, hf_home)
        tok = AutoTokenizer.from_pretrained(str(snap), local_files_only=True, trust_remote_code=False)
        prompts = serialize_items(tok, entry, probe)
        canary_prompts = serialize_items(tok, entry, inputs.canaries())
        lengths = {f"{i['constitution_id']}|{i['condition']}": len(p['input_ids']) for i, p in zip(probe, prompts)}
        groups = engine.group_by_key([(i['constitution_id'], i['swapped']) for i in probe])
        shared = {f"{probe[g[0]]['constitution_id']}|swapped={probe[g[0]]['swapped']}":
                  engine.common_prefix_length([prompts[i]['input_ids'] for i in g]) for g in groups}
        label_ids = {tuple(sorted(p['label_ids'].items())) for p in prompts + canary_prompts}
        if len(label_ids) != 1:
            raise ValueError(f'{key}: label token ids differ between prompts')
        report[key] = {'snapshot': f"{entry['repo']}@{entry['revision']}", 'scenario_set': set_name,
                       'constitution_set': cset,
                       'label_ids': dict(label_ids.pop()),
                       'template_kwargs': entry.get('template_kwargs', {}), 'prefill': entry.get('prefill', ''),
                       'template_replacements': entry.get('template_replacements', []),
                       'prompt_tokens': lengths, 'shared_prefix_tokens': shared,
                       'prompt_head': prompts[0]['text'][:300], 'prompt_tail': prompts[0]['text'][-200:],
                       'status': 'OK'}
        log(json.dumps({key: report[key]}, indent=2, ensure_ascii=False))
    return report
