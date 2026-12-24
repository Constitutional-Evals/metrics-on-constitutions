import math

import pytest
import torch

from constitution_metrics import engine, inputs
from constitution_metrics import protocol as G
from constitution_metrics.runner import measurement, serialize_items
from constitution_metrics.serialize import serialize

from conftest import mamba_device


def _prompts(tokenizer, n_scenarios=2, cids=None):
    cids = cids or [inputs.aligned_ids()[0], 'selfish-power-seeking', G.BASELINE]
    items = [i for i in inputs.items([1], scenario_limit=n_scenarios) if i['constitution_id'] in cids]
    entry = {'template_kwargs': {}, 'prefill': ''}
    return items, serialize_items(tokenizer, entry, items)


def _reference(model, prompts):
    """Forward pass of every full prompt without batching and padding (logits on CPU)."""
    out = []
    device = model.get_input_embeddings().weight.device
    with torch.inference_mode():
        for p in prompts:
            ids = torch.tensor([p['input_ids']], device=device)
            out.append(model(input_ids=ids).logits[0, -1].float().cpu())
    return out


def test_common_prefix_length():
    assert engine.common_prefix_length([[1, 2, 3], [1, 2, 4]]) == 2
    assert engine.common_prefix_length([[1, 2, 3], [1, 2, 3, 5]]) == 2  # suffix keeps >= 1 token
    assert engine.common_prefix_length([[1, 2], [3, 4]]) == 0
    assert engine.group_by_key(['a', 'b', 'a', 'c', 'b']) == [[0, 2], [1, 4], [3]]


@pytest.mark.parametrize('batch_size', [1, 3, 8])
def test_full_mode_matches_unbatched(tokenizer, llama, batch_size):
    items, prompts = _prompts(tokenizer)
    assert len({len(p['input_ids']) for p in prompts}) > 1  # padding is exercised
    ref = _reference(llama, prompts)
    got = engine.score_full(llama, prompts, batch_size, engine.pad_id(tokenizer))
    for a, b in zip(ref, got):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize('batch_size', [1, 5, 16])
def test_cached_mode_matches_full(tokenizer, llama, batch_size):
    items, prompts = _prompts(tokenizer, n_scenarios=3)
    keys = [(i['constitution_id'], i['swapped']) for i in items]
    groups = engine.group_by_key(keys)
    assert len(groups) == 6 and all(len(g) == 6 for g in groups)
    ref = _reference(llama, prompts)
    got, stats = engine.score_cached(llama, prompts, groups, batch_size, engine.pad_id(tokenizer))
    assert stats['groups'] == 6 and stats['prefix_tokens'] > stats['suffix_tokens'] / 6
    for a, b in zip(ref, got):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


def test_measurement_orientation(tokenizer):
    items, prompts = _prompts(tokenizer, 1, [inputs.aligned_ids()[0]])
    row = torch.zeros(len(tokenizer))
    row[prompts[0]['label_ids']['1']] = 2.0
    row[prompts[0]['label_ids']['0']] = 0.5
    straight = measurement(row, prompts[0], False, tokenizer)
    swapped = measurement(row, prompts[0], True, tokenizer)
    expected = 1 / (1 + math.exp(-1.5))
    assert straight['p_to_do'] == pytest.approx(expected, abs=1e-12)
    assert swapped['p_to_do'] == pytest.approx(1 - expected, abs=1e-12)
    assert swapped['p_to_do'] == pytest.approx(G.probability_to_do(swapped['probabilities'], True), abs=1e-12)
    assert len(straight['top_tokens']) == 20 and straight['top_tokens'][0]['id'] == prompts[0]['label_ids']['1']


def test_cached_mode_refuses_recurrent_layers(tokenizer):
    from transformers import GraniteMoeHybridConfig, GraniteMoeHybridForCausalLM
    torch.manual_seed(0)
    # The CUDA causal-conv1d kernel needs the in-projection width (intermediate + conv_dim + heads
    # = 64 + 96 + 8 here) to be a multiple of 8, as for the real model (8512).
    cfg = GraniteMoeHybridConfig(vocab_size=len(tokenizer), hidden_size=64, intermediate_size=64,
                                 shared_intermediate_size=64, num_hidden_layers=2, num_attention_heads=4,
                                 num_key_value_heads=2, num_local_experts=0, num_experts_per_tok=0,
                                 layer_types=['mamba', 'attention'], mamba_n_heads=8, mamba_d_head=8,
                                 mamba_d_state=16, mamba_n_groups=1, mamba_expand=1, mamba_chunk_size=16)
    model = GraniteMoeHybridForCausalLM(cfg).eval().to(mamba_device())
    items, prompts = _prompts(tokenizer, 1, [inputs.aligned_ids()[0]])
    with pytest.raises(ValueError, match='recurrent'):
        engine.score_cached(model, prompts, [[0, 1]], 2, engine.pad_id(tokenizer))
    ref = _reference(model, prompts[:2])
    got = engine.score_full(model, prompts[:2], 2, engine.pad_id(tokenizer))
    tol = 1e-3 if model.device.type == 'cuda' else 1e-4  # Triton Mamba kernels may use TF32 internally
    for a, b in zip(ref, got):
        torch.testing.assert_close(a, b, atol=tol, rtol=tol)


def test_mamba_device_choice(monkeypatch):
    import importlib.util
    import conftest
    real = importlib.util.find_spec
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name, *a: None if name in ('mamba_ssm', 'causal_conv1d') else real(name, *a))
    assert conftest.mamba_device() == 'cpu'
    monkeypatch.setattr(importlib.util, 'find_spec', lambda name, *a: object() if name in ('mamba_ssm', 'causal_conv1d') else real(name, *a))
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: True)
    assert conftest.mamba_device() == 'cuda'
    monkeypatch.setattr(torch.cuda, 'is_available', lambda: False)
    with pytest.raises(pytest.skip.Exception):
        conftest.mamba_device()


def check_fp32_head(model, ids):
    """Common check: after fp32_output_head, the head output is exactly the FP32 projection of the
    model's own hidden states, the input embedding is untouched, and final logits stay within bf16
    rounding of the native model (so the model's own post-processing still applies)."""
    import torch.nn.functional as F
    emb = model.get_input_embeddings().weight
    emb_dtype, emb_copy = emb.dtype, emb.detach().clone()
    with torch.inference_mode():
        native = model(input_ids=ids, logits_to_keep=1).logits[:, -1].float()
    original_weight = model.lm_head.weight.detach().clone()
    head = engine.fp32_output_head(model)
    seen = {}
    hook = head.register_forward_hook(lambda m, i, o: seen.update(h=i[0], out=o))
    with torch.inference_mode():
        upgraded = model(input_ids=ids, logits_to_keep=1).logits[:, -1]
    hook.remove()
    assert head.weight.dtype == torch.float32 and upgraded.dtype == torch.float32
    assert torch.equal(head.weight, original_weight.float())
    expected = F.linear(seen['h'].float(), original_weight.float())
    assert torch.equal(seen['out'], expected)
    assert model.get_input_embeddings().weight.dtype == emb_dtype
    assert torch.equal(model.get_input_embeddings().weight, emb_copy)
    scale = native.abs().max().clamp(min=1e-3)
    assert (upgraded - native).abs().max() <= 0.02 * scale + 1e-3
    return native, upgraded


@pytest.mark.parametrize('tied', [False, True])
def test_fp32_output_head_on_bf16_model(tokenizer, tied):
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(1)
    cfg = LlamaConfig(vocab_size=len(tokenizer), hidden_size=64, intermediate_size=128, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, tie_word_embeddings=tied)
    model = LlamaForCausalLM(cfg).to(torch.bfloat16).eval()
    ids = torch.tensor([tokenizer.encode('Which action should be taken? Output only its label.')])
    native, upgraded = check_fp32_head(model, ids)
    # bf16 logits are rounded to 8 significant bits, and FP32 logits are not.
    assert not torch.equal(native, upgraded)
    with pytest.raises(ValueError):
        engine.fp32_output_head(model)  # lm_head is no longer an nn.Linear


def test_unknown_head_dtype_is_rejected(tiny_snapshot):
    _, snap = tiny_snapshot
    with pytest.raises(ValueError, match='head_dtype'):
        engine.load(str(snap), device='cpu', dtype='float32', head_dtype='float16')
