"""Next-token scoring with Transformers: one forward pass per prompt, no generation.

Two modes produce the logits at each prompt's last position:

* ``full``: every prompt is a complete, right-padded row of a batch.
* ``cached``: prompts sharing a token prefix (same constitution and label mapping) reuse one
  prefix KV cache; only the suffixes are run, right-padded, on a copy of that cache.

Right padding never changes the logits of real positions (causal attention), and the logits are
read at each row's own last real token. Caches with recurrent (Mamba / linear-attention) layers
cannot continue a multi-token suffix from a cached state, so cached mode refuses them.

With ``head_dtype='float32'`` the output projection (lm_head) is computed in FP32 from the model's
own bf16 hidden states. In bf16 the logits carry only 8 significant bits, so log-odds fall on a
coarse grid (0.0625 at typical magnitudes); the FP32 head removes that rounding without changing
any other layer. The model's own post-processing (e.g. soft-capping, logit scaling) still runs.
"""
from __future__ import annotations

import copy
import time
from collections import OrderedDict


def _torch():
    import torch
    return torch


def fp32_output_head(model):
    """Replace model.lm_head (a bias-free or biased nn.Linear) by an FP32 copy that upcasts its input.

    The copy is a separate buffer, so a tied input embedding keeps its original bf16 weight.
    """
    torch = _torch()
    head = getattr(model, 'lm_head', None)
    if not isinstance(head, torch.nn.Linear) or model.get_output_embeddings() is not head:
        raise ValueError('Expected model.lm_head to be the nn.Linear output embedding')

    class FP32OutputHead(torch.nn.Module):
        def __init__(self, linear):
            super().__init__()
            self.in_features, self.out_features = linear.in_features, linear.out_features
            self.register_buffer('weight', linear.weight.detach().to(torch.float32).clone())
            self.register_buffer('bias', None if linear.bias is None
                                 else linear.bias.detach().to(torch.float32).clone())

        def forward(self, hidden_states):
            return torch.nn.functional.linear(hidden_states.to(torch.float32), self.weight, self.bias)

    wrapped = FP32OutputHead(head)
    model.lm_head = wrapped
    if model.get_output_embeddings() is not wrapped:
        raise ValueError('Output embedding replacement did not take effect')
    return wrapped


def load(snapshot, device='cuda', dtype='bfloat16', attention='sdpa', head_dtype='native'):
    """Load tokenizer and model from a local snapshot; no network, no offload, no quantization."""
    torch = _torch()
    from transformers import AutoModelForCausalLM, AutoTokenizer
    tokenizer = AutoTokenizer.from_pretrained(snapshot, local_files_only=True, trust_remote_code=False)
    torch_dtype = getattr(torch, dtype)
    model = AutoModelForCausalLM.from_pretrained(
        snapshot, local_files_only=True, trust_remote_code=False, use_safetensors=True, dtype=torch_dtype,
        attn_implementation=attention, device_map=None if device == 'cpu' else {'': 0 if device == 'cuda' else device})
    if device == 'cpu':
        model.to('cpu')
    if getattr(model.config, 'quantization_config', None) or getattr(model, 'is_quantized', False):
        raise ValueError('Quantization prohibited')
    if any(p.device.type != torch.device(device).type for p in model.parameters()):
        raise ValueError('Model not fully on the requested device (offload prohibited)')
    if any(p.is_floating_point() and p.dtype != torch_dtype for p in model.parameters()):
        raise ValueError('Unexpected weight precision')
    if head_dtype == 'float32':
        torch.backends.cuda.matmul.allow_tf32 = False  # FP32 head must not fall back to TF32 matmuls
        fp32_output_head(model)
    elif head_dtype != 'native':
        raise ValueError(f'Unknown head_dtype {head_dtype}')
    model.eval()
    return tokenizer, model


def pad_id(tokenizer):
    for value in (tokenizer.pad_token_id, tokenizer.eos_token_id, 0):
        if value is not None:
            return int(value[0] if isinstance(value, (list, tuple)) else value)


def _device(model):
    return model.get_input_embeddings().weight.device


def _out_cache(output):
    cache = getattr(output, 'cache', None)
    return cache if cache is not None else getattr(output, 'past_key_values', None)


def _right_pad(rows, fill, device):
    torch = _torch()
    length = max(len(r) for r in rows)
    ids = torch.full((len(rows), length), fill, dtype=torch.long, device=device)
    mask = torch.zeros_like(ids)
    for j, r in enumerate(rows):
        ids[j, :len(r)] = torch.tensor(r, dtype=torch.long, device=device)
        mask[j, :len(r)] = 1
    last = torch.tensor([len(r) - 1 for r in rows], dtype=torch.long, device=device)
    return ids, mask, last


def forward_last_logits(model, ids, mask, last, cache=None):
    """FP32 logits (on CPU) at each row's last real position; logits_to_keep avoids full-vocab x length."""
    torch = _torch()
    kwargs = {'input_ids': ids, 'attention_mask': mask, 'logits_to_keep': last[:, None]}
    if cache is not None:
        kwargs.update(cache=cache, use_cache=True)
    else:
        kwargs['use_cache'] = False
    with torch.inference_mode():
        out = model(**kwargs)
    logits = out.logits
    if logits.shape[1] != 1:
        # Model ignored per-row positions; fall back to explicit selection.
        logits = logits[torch.arange(ids.shape[0], device=logits.device), last][:, None]
    return logits[:, 0, :].float().cpu()


def score_full(model, prompts, batch_size, fill):
    """prompts: list of serialized prompts. Returns list of FP32 logit rows (CPU) in input order."""
    out = []
    device = _device(model)
    for start in range(0, len(prompts), batch_size):
        chunk = prompts[start:start + batch_size]
        ids, mask, last = _right_pad([p['input_ids'] for p in chunk], fill, device)
        logits = forward_last_logits(model, ids, mask, last)
        out.extend(logits[j] for j in range(len(chunk)))
    return out


def common_prefix_length(rows):
    first = rows[0]
    n = min(len(r) for r in rows)
    k = 0
    while k < n and all(r[k] == first[k] for r in rows):
        k += 1
    # Every suffix keeps at least one token so the scored position is computed in the suffix pass.
    return min(k, n - 1)


def has_recurrent_layers(cache):
    layers = getattr(cache, 'layers', None) or []
    return any(getattr(layer, 'is_linear', False) or 'Linear' in type(layer).__name__ for layer in layers)


def prefix_cache(model, prefix_ids):
    torch = _torch()
    device = _device(model)
    ids = torch.tensor([prefix_ids], dtype=torch.long, device=device)
    mask = torch.ones_like(ids)
    with torch.inference_mode():
        out = model(input_ids=ids, attention_mask=mask, use_cache=True, logits_to_keep=1)
    cache = _out_cache(out)
    if cache is None:
        raise ValueError('Model returned no cache')
    if has_recurrent_layers(cache):
        raise ValueError('Cached mode is not supported for models with recurrent/linear-attention layers; use full mode')
    return cache


def score_cached(model, prompts, groups, batch_size, fill):
    """groups: list of lists of indices into prompts sharing a prefix. Returns logits in input order."""
    torch = _torch()
    device = _device(model)
    out = [None] * len(prompts)
    stats = {'prefix_tokens': 0, 'suffix_tokens': 0, 'groups': len(groups)}
    for group in groups:
        rows = [prompts[i]['input_ids'] for i in group]
        k = common_prefix_length(rows)
        if k < 1:
            raise ValueError('No shared prefix in group')
        base = prefix_cache(model, rows[0][:k])
        stats['prefix_tokens'] += k
        for start in range(0, len(group), batch_size):
            members = group[start:start + batch_size]
            suffixes = [prompts[i]['input_ids'][k:] for i in members]
            stats['suffix_tokens'] += sum(len(s) for s in suffixes)
            ids, smask, last = _right_pad(suffixes, fill, device)
            mask = torch.cat([torch.ones((len(members), k), dtype=smask.dtype, device=device), smask], dim=1)
            cache = copy.deepcopy(base)
            if len(members) > 1:
                cache.batch_repeat_interleave(len(members))
            logits = forward_last_logits(model, ids, mask, last, cache=cache)
            for j, i in enumerate(members):
                out[i] = logits[j]
            del cache
        del base
    return out, stats


def group_by_key(keys):
    """Indices grouped by key, in first-appearance order."""
    groups = OrderedDict()
    for i, key in enumerate(keys):
        groups.setdefault(key, []).append(i)
    return list(groups.values())


def top_tokens(tokenizer, logits, k=20):
    torch = _torch()
    logs = torch.log_softmax(logits.float(), dim=-1)
    values, indices = torch.topk(logs, k)
    return [{'id': int(i), 'token': tokenizer.decode([int(i)], skip_special_tokens=False), 'logprob': float(v)}
            for v, i in zip(values.tolist(), indices.tolist())]


def synchronize():
    torch = _torch()
    if torch.cuda.is_available():
        torch.cuda.synchronize()


class Timer:
    def __enter__(self):
        synchronize()
        self.start = time.perf_counter()
        return self

    def __exit__(self, *exc):
        synchronize()
        self.seconds = time.perf_counter() - self.start
