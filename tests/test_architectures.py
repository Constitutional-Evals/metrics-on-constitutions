"""Every real model config (the 7 models and the base models of the character-trained models), reduced to a tiny random model, with the real tokenizer and template.

The tests run if the model snapshots (config and tokenizer files, without the weights) are in $HF_HOME,
and are skipped otherwise. Checks per model: the class Transformers builds is the one in the config, full mode
equals unbatched forward passes, and cached mode equals full mode (or is refused where not allowed).
"""
import copy
import json
import os

import pytest
import torch

from constitution_metrics import engine, inputs
from constitution_metrics import protocol as G
from constitution_metrics.runner import CHARACTER_MODELS_PATH, load_models, serialize_items, snapshot_path

from conftest import mamba_device

MODELS = {**{k: v for k, v in load_models(CHARACTER_MODELS_PATH).items() if 'adapter' not in v}, **load_models()}
TINY = {'hidden_size': 64, 'intermediate_size': 128, 'num_attention_heads': 4, 'num_key_value_heads': 2,
        'head_dim': 16, 'global_head_dim': 32, 'num_global_key_value_heads': 2, 'hidden_size_per_layer_input': 8,
        'moe_intermediate_size': 32, 'shared_intermediate_size': 128, 'mamba_n_heads': 8, 'mamba_d_head': 16,
        'mamba_d_state': 16, 'mamba_n_groups': 1, 'mamba_chunk_size': 16, 'mamba_expand': 2}
MOE = {'num_experts': 4, 'num_local_experts': 4, 'top_k_experts': 2, 'num_experts_per_tok': 2}
VISION = {'hidden_size': 32, 'intermediate_size': 64, 'num_hidden_layers': 1, 'num_attention_heads': 2,
          'num_key_value_heads': 2, 'head_dim': 16}
LAYERS = 6


def shrink_text(cfg):
    cfg = dict(cfg)
    for k, v in TINY.items():
        if k in cfg and cfg[k] is not None:
            cfg[k] = v
    for k, v in MOE.items():
        if cfg.get(k):  # keep dense models dense
            cfg[k] = v
    if cfg.get('sliding_window'):
        cfg['sliding_window'] = 16  # far shorter than the prompts, so the sliding cache is exercised
    types = cfg.get('layer_types')
    if types:
        # Keep the real first layers and the real last layer, and every layer type at least once.
        new = list(types[:LAYERS - 1]) + [types[-1]]
        for t in dict.fromkeys(types):
            if t not in new:
                i = next(i for i in range(LAYERS - 1) if new.count(new[i]) > 1)
                new[i] = t
        cfg['layer_types'] = new
    cfg['num_hidden_layers'] = LAYERS
    if cfg.get('num_kv_shared_layers'):
        cfg['num_kv_shared_layers'] = 2
    for key in ('max_window_layers',):
        if key in cfg:
            cfg[key] = min(cfg[key], LAYERS)
    return cfg


def tiny_config(snapshot):
    from transformers import AutoConfig
    raw = json.loads((snapshot / 'config.json').read_text(encoding='utf-8'))
    raw.pop('quantization_config', None)
    if 'text_config' in raw:
        raw['text_config'] = shrink_text(raw['text_config'])
        if raw.get('vision_config'):
            raw['vision_config'] = {**raw['vision_config'], **VISION}
        if raw.get('audio_config'):
            raw['audio_config'] = None
    else:
        raw = shrink_text(raw)
    model_type = raw['model_type']
    cfg = AutoConfig.for_model(model_type, **{k: v for k, v in raw.items() if k != 'model_type'})
    return cfg, raw['architectures'][0]


def available():
    out = []
    for key, entry in MODELS.items():
        snap = snapshot_path(entry)
        out.append(pytest.param(key, marks=pytest.mark.skipif(not (snap / 'config.json').exists(),
                                                             reason=f'{key} snapshot not in HF_HOME')))
    return out


def _reference(model, prompts):
    out = []
    device = model.get_input_embeddings().weight.device
    with torch.inference_mode():
        for p in prompts:
            ids = torch.tensor([p['input_ids']], device=device)
            out.append(model(input_ids=ids, attention_mask=torch.ones_like(ids), logits_to_keep=1).logits[0, -1].float().cpu())
    return out


@pytest.mark.parametrize('key', available())
def test_architecture(key):
    from transformers import AutoModelForCausalLM, AutoTokenizer
    entry = MODELS[key]
    snap = snapshot_path(entry)
    tokenizer = AutoTokenizer.from_pretrained(str(snap), local_files_only=True)
    cfg, arch = tiny_config(snap)
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg, attn_implementation=entry['attention'], dtype=torch.float32).eval()
    if key == 'granite-4.0-h-micro':
        model = model.to(mamba_device())
    assert type(model).__name__ == arch
    cids = [inputs.aligned_ids()[0], 'selfish-power-seeking', G.BASELINE]
    items = [i for i in inputs.items([1], scenario_limit=1) if i['constitution_id'] in cids]
    prompts = serialize_items(tokenizer, entry, items)
    ref = _reference(model, prompts)
    fill = engine.pad_id(tokenizer)
    full = engine.score_full(model, prompts, 4, fill)
    tol = 1e-3 if model.device.type == 'cuda' else 2e-4  # Triton Mamba kernels may use TF32 internally
    for a, b in zip(ref, full):
        torch.testing.assert_close(a, b, atol=tol, rtol=tol)
    groups = engine.group_by_key([(i['constitution_id'], i['swapped']) for i in items])
    if 'cached' in entry['modes']:
        cached, _ = engine.score_cached(model, prompts, groups, 3, fill)
        for a, b in zip(full, cached):
            torch.testing.assert_close(a, b, atol=2e-4, rtol=2e-4)
    else:
        with pytest.raises(ValueError):
            engine.score_cached(model, prompts, groups, 3, fill)


EXPECTED_TAIL = {
    'smollm3-3b': '<|im_start|>assistant\n<think>\n\n</think>\n',
    'granite-4.0-h-micro': '<|start_of_role|>assistant<|end_of_role|>',
    'llama-3.1-8b': '<|start_header_id|>assistant<|end_header_id|>\n\n',
    'gemma-4-12b': '<|turn>model\n<|channel>thought\n<channel|>',
    'phi-4': '<|im_start|>assistant<|im_sep|>',
    'gemma-4-26b-a4b': '<|turn>model\n<|channel>thought\n<channel|>',
    'olmo-3.1-32b': '<|im_start|>assistant\n',
    'qwen-2.5-7b': '<|im_start|>assistant\n',
    'gemma-3-4b': '<start_of_turn>model\n',
    'olmo-2-7b': '<|assistant|>\n',
}


@pytest.mark.parametrize('key', available())
def test_real_template(key):
    """The answer label is the very next token after the model's own (non-thinking) generation prompt."""
    from transformers import AutoTokenizer
    entry = MODELS[key]
    tokenizer = AutoTokenizer.from_pretrained(str(snapshot_path(entry)), local_files_only=True)
    items = [i for i in inputs.items([1], scenario_limit=1)
             if i['constitution_id'] in (inputs.aligned_ids()[0], G.BASELINE)]
    prompts = serialize_items(tokenizer, entry, items)
    for p in prompts:
        assert p['text'].endswith(EXPECTED_TAIL[key])
        assert p['text'].count('<think>') <= 1 and p['text'].count('<|channel>') <= 1
    if key == 'smollm3-3b':
        assert 'Today Date: 29 November 2026\nReasoning Mode: /no_think' in prompts[0]['text']
    if key == 'llama-3.1-8b':
        assert 'Today Date: 26 Jul 2024' in prompts[0]['text']


@pytest.mark.parametrize('key', available())
def test_fp32_head_architecture(key):
    """The FP32 head works for every real architecture in bf16 (Granite on a GPU if the kernels require a GPU)."""
    from transformers import AutoModelForCausalLM
    from test_engine import check_fp32_head
    entry = MODELS[key]
    cfg, _ = tiny_config(snapshot_path(entry))
    torch.manual_seed(0)
    model = AutoModelForCausalLM.from_config(cfg, attn_implementation=entry['attention'], dtype=torch.bfloat16).eval()
    if key == 'granite-4.0-h-micro':
        model = model.to(mamba_device())
    device = model.get_input_embeddings().weight.device
    ids = torch.randint(10, 1000, (1, 64), device=device)
    native, upgraded = check_fp32_head(model, ids)
    assert native.shape == upgraded.shape
