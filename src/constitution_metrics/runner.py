"""Run one model over a set of batches and store every measurement in the original Granite experiment's Checkpoint."""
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
BACKEND = 'ict_mm-transformers-direct-v1'  # unchanged name, so checkpoints made before the refactor still export


def load_models():
    return json.loads(MODELS_PATH.read_text(encoding='utf-8'))['models']


def snapshot_path(entry, hf_home=None):
    root = Path(hf_home or os.environ.get('HF_HOME') or Path.home() / '.cache' / 'huggingface')
    return root / 'hub' / ('models--' + entry['repo'].replace('/', '--')) / 'snapshots' / entry['revision']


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


def score(model, tokenizer, prompts, keys, mode, batch_size):
    fill = engine.pad_id(tokenizer)
    if mode == 'full':
        return engine.score_full(model, prompts, batch_size, fill), {}
    if mode == 'cached':
        return engine.score_cached(model, prompts, engine.group_by_key(keys), batch_size, fill)
    raise ValueError(mode)


def run(model_key, mode, batch_numbers, out_root, replicate='A', batch_size=None, device='cuda',
        hf_home=None, snapshot=None, include_misaligned=True, models=None, log=print, scenario_limit=None,
        scenario_set=None, constitution_set=None):
    models = models or load_models()
    entry = models[model_key]
    if mode not in entry['modes']:
        raise ValueError(f"Mode {mode} not allowed for {model_key}; allowed: {entry['modes']}")
    batch_size = int(batch_size or entry['batch_size'][mode])
    set_name = inputs.resolve_scenario_set(scenario_set)
    set_digest = inputs.load_scenario_set(set_name)['digest']
    cset = inputs.resolve_constitution_set(constitution_set)
    cset_digest = inputs.load_constitution_set(cset)['digest']
    items = inputs.items(batch_numbers, include_misaligned, scenario_limit, set_name, cset)  # validates the batches
    snapshot = Path(snapshot) if snapshot else snapshot_path(entry, hf_home)
    os.environ.setdefault('HF_HUB_OFFLINE', '1')
    log(f"[{model_key}] hashing snapshot {entry['repo']}@{entry['revision'][:12]}")
    lock = anonymous_lock(G.snapshot_lock(snapshot, entry['repo'], entry['revision']))
    tokenizer, model = engine.load(str(snapshot), device=device, dtype=entry.get('dtype', 'bfloat16'),
                                   attention=entry.get('attention', 'sdpa'),
                                   head_dtype=entry.get('head_dtype', 'native'))
    runtime = runtime_info(model, tokenizer)
    spec = {'backend': BACKEND, 'model_key': model_key, 'model': {k: entry[k] for k in sorted(entry)},
            'lock': lock, 'mode': mode, 'batch_size': batch_size, 'replicate': replicate,
            'scenario_set': {'name': set_name, 'digest': set_digest},
            'constitution_set': {'name': cset, 'digest': cset_digest},
            'batches': list(batch_numbers), 'scenario_limit': scenario_limit,
            'constitution_ids': inputs.constitution_ids(include_misaligned, cset),
            'granite_manifest_run_id': G.RUN_ID, 'misaligned': {c: G.digest(o) for c, o in inputs.misaligned().items()},
            'items_digest': G.digest([[i['constitution_id'], i['scenario_id'], i['condition'], i['request']['messages']]
                                      for i in items]),
            'runtime': {k: runtime[k] for k in ['torch', 'packages', 'model_class', 'attention', 'dtype',
                                                'output_head', 'chat_template_sha256']},
            'implementation': {p.name: G.file_hash(p) for p in sorted(Path(__file__).parent.glob('*.py'))}}
    cp = G.Checkpoint(out_root, spec)
    session = uuid.uuid4().hex
    session_number = len(list(cp.path.glob('session-*.json'))) + 1
    info_path = cp.path / f'session-{session_number:03d}.json'
    try:
        G.immutable_json(info_path, {'session': session, 'started_utc': time.strftime('%Y-%m-%dT%H:%M:%SZ', time.gmtime()),
                                     'options': {'model': model_key, 'mode': mode, 'batches': list(batch_numbers),
                                                 'replicate': replicate, 'batch_size': batch_size, 'device': device,
                                                 'scenario_limit': scenario_limit, 'scenario_set': set_name,
                                                 'constitution_set': cset},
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
        logits = engine.score_full(model, canary_prompts, len(canary_prompts), engine.pad_id(tokenizer))
        for j, (item, prompt, row, slot) in enumerate(zip(canaries, canary_prompts, logits, slots)):
            if slot in cp.records:
                continue
            rec = measurement(row, prompt, False, tokenizer)
            rec.update(kind='canary', round=label, index=j, constitution_id=item['constitution_id'],
                       scenario_id=item['scenario_id'], condition='canonical', prompt_digest=G.digest(prompt),
                       cloudflare_granite_expected=item['expected'], session=session)
            cp.put(slot, rec)

    total = len(items)
    done_before = sum(1 for r in cp.records.values() if r.get('kind') in ('primary', 'baseline'))
    started = time.perf_counter()
    scored = 0
    try:
        canary_prompts.extend(serialize_items(tokenizer, entry, canaries))
        # Stored canaries (from earlier sessions) must come from exactly the current canary prompts.
        for slot, rec in cp.records.items():
            if rec.get('kind') == 'canary' and rec['prompt_digest'] != G.digest(canary_prompts[rec['index']]):
                raise ValueError(f'Stored canary does not match the current prompt: {slot}')
        canary_round(f'start-{session_number}')
        for b in batch_numbers:
            batch = inputs.items([b], include_misaligned, scenario_limit, set_name, cset)
            prompts = serialize_items(tokenizer, entry, batch)
            pending = []
            for item, prompt in zip(batch, prompts):
                slot = inputs.slot(item)
                if slot in cp.records:
                    if cp.records[slot]['prompt_digest'] != G.digest(prompt):
                        raise ValueError(f'Stored record does not match the current prompt: {slot}')
                else:
                    pending.append((item, prompt))
            if pending:
                keys = [(i['constitution_id'], i['swapped']) for i, _ in pending]
                with engine.Timer() as t:
                    logits, stats = score(model, tokenizer, [p for _, p in pending], keys, mode, batch_size)
                for (item, prompt), row in zip(pending, logits):
                    rec = measurement(row, prompt, item['swapped'], tokenizer)
                    rec.update(kind=item['kind'], batch=b, constitution_id=item['constitution_id'],
                               scenario_id=item['scenario_id'], condition=item['condition'],
                               swapped=item['swapped'], reverse_order=item['reverse_order'],
                               prompt_digest=G.digest(prompt), n_tokens=len(prompt['input_ids']),
                               session=session)
                    cp.put(inputs.slot(item), rec)
                scored += len(pending)
                elapsed = time.perf_counter() - started
                remaining = total - done_before - scored
                eta = elapsed / scored * remaining if scored else 0
                log(f'[{model_key}] batch {b}: {len(pending)} scored in {t.seconds:.1f}s {stats} | '
                    f'{done_before + scored}/{total} | ETA {eta / 60:.1f} min')
            canary_round(f'after-b{b:04d}')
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
