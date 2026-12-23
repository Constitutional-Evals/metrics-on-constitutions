"""LoRA adapters of character-trained models, applied next to the base model's weights.

A model entry (configs/character-models.json) may name an ``adapter``: a Hugging Face repository at a fixed revision
and one or more parts ``{"subfolder": ..., "weight": ...}``. One part with weight 1 is an ordinary LoRA layer,
y = W x + (alpha / r) B (A x). Several parts are first combined as the Open Character Training code combines its DPO and
SFT adapters (PEFT ``add_weighted_adapter`` with ``combination_type='linear'``): with s_i = sqrt(weight_i alpha_i / r_i),
the layer is y = W x + (sum_i s_i B_i) ((sum_i s_i A_i) x).

The adapter is not merged into W. The weights are stored in bf16, and a merged weight must be rounded to bf16 again, which
removes every change smaller than half the spacing of the stored values. As in PEFT, W x is computed in the model's own
precision and the adapter's part in FP32.
"""
from __future__ import annotations

import json
import math
import re
from pathlib import Path

# Settings of adapter_config.json that would need more than W x + scale * B A x.
UNSUPPORTED = ('use_rslora', 'use_dora', 'modules_to_save', 'rank_pattern', 'alpha_pattern', 'layer_replication', 'fan_in_fan_out',
               'lora_bias', 'trainable_token_indices', 'exclude_modules')
OTHER_MODALITY = ('vision', 'audio')  # name parts of layers that a text prompt never reaches
KEY = re.compile(r'^(?:.*?\.)?(layers\.\d+\..+)\.lora_(A|B)(?:\.default)?\.weight$')


def read_adapter(folder):
    """{layer path: (A, B)} in FP32 and the scale alpha / r of one adapter folder.

    The Gemma 3 adapters also hold LoRA weights for the vision tower, whose layer names end like those of the language
    model. A text prompt never reaches the vision tower, so its weights are left out."""
    import torch
    from safetensors.torch import load_file
    folder = Path(folder)
    cfg = json.loads((folder / 'adapter_config.json').read_text(encoding='utf-8'))
    if cfg.get('peft_type') != 'LORA' or cfg.get('bias', 'none') != 'none' or any(cfg.get(k) for k in UNSUPPORTED):
        raise ValueError(f'Unsupported adapter settings in {folder.name}: '
                         + str({k: cfg.get(k) for k in ('peft_type', 'bias', *UNSUPPORTED) if cfg.get(k)}))
    parts = {}
    for name, tensor in load_file(folder / 'adapter_model.safetensors').items():
        if any(word in name for word in OTHER_MODALITY):
            continue
        m = KEY.match(name)
        if not m:
            raise ValueError(f'Unexpected adapter tensor {name}')
        sides = parts.setdefault(m.group(1), {})
        if m.group(2) in sides:
            raise ValueError(f'Two adapter tensors for {m.group(1)}: {name}')
        if not torch.isfinite(tensor).all():
            raise ValueError(f'Nonfinite adapter tensor {name}')
        sides[m.group(2)] = tensor.to(torch.float32)
    for path, ab in parts.items():
        if set(ab) != {'A', 'B'} or ab['A'].shape[0] != cfg['r'] or ab['B'].shape[1] != cfg['r']:
            raise ValueError(f'Incomplete or misshapen adapter for {path}')
    if not parts:
        raise ValueError(f'No LoRA tensors in {folder}')
    return {p: (ab['A'], ab['B']) for p, ab in parts.items()}, cfg['lora_alpha'] / cfg['r']


def combine(adapters):
    """[(layers, scale, weight), ...] -> {layer path: (A, B)} in FP32, with all factors included."""
    paths = set(adapters[0][0])
    if any(set(layers) != paths for layers, _, _ in adapters):
        raise ValueError('The parts of an adapter must cover the same layers')
    if any(not w > 0 for _, _, w in adapters):
        raise ValueError('Adapter weights must be positive')
    factors = [math.sqrt(w * scale) for _, scale, w in adapters]
    return {path: tuple(sum(f * layers[path][side] for f, (layers, _, _) in zip(factors, adapters)) for side in (0, 1))
            for path in sorted(paths)}


def find_layer(modules, path):
    """The name of the one language-model layer that ends with ``path`` (vision towers of multimodal models are skipped)."""
    hits = [n for n in modules if (n == path or n.endswith('.' + path)) and not any(word in n for word in OTHER_MODALITY)]
    if len(hits) != 1:
        raise ValueError(f'Adapter layer {path} matches {len(hits)} modules: {hits[:3]}')
    return hits[0]


def lora_layer(linear, a, b):
    """``linear`` followed by the adapter's part b (a x), which is added in FP32."""
    import torch

    class LoRALinear(torch.nn.Module):
        def __init__(self):
            super().__init__()
            self.in_features, self.out_features = linear.in_features, linear.out_features
            self.base = linear
            self.register_buffer('a', a.to(linear.weight.device))
            self.register_buffer('b', b.to(linear.weight.device))

        @property
        def weight(self):
            return self.base.weight

        def forward(self, x):
            y = self.base(x)
            change = torch.nn.functional.linear(torch.nn.functional.linear(x.to(torch.float32), self.a), self.b)
            return (y + change).to(y.dtype)
    return LoRALinear()


def attach(model, folders):
    """Add an adapter to the model in place. ``folders``: [(folder, weight), ...]. Returns the number of layers changed."""
    import torch
    parts = combine([(*read_adapter(folder), weight) for folder, weight in folders])
    modules = {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear)}
    names = {path: find_layer(modules, path) for path in parts}  # all layers are found and checked before any is changed
    for path, (a, b) in parts.items():
        shape = tuple(modules[names[path]].weight.shape)
        if (b.shape[0], a.shape[1]) != shape:
            raise ValueError(f'Adapter shape {(b.shape[0], a.shape[1])} does not fit {path} {shape}')
    for path, (a, b) in parts.items():
        parent, _, child = names[path].rpartition('.')
        setattr(model.get_submodule(parent), child, lora_layer(modules[names[path]], a, b))
    return len(parts)
