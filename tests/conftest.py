"""Offline fixtures: a small byte-level BPE tokenizer and tiny randomly initialized models (CPU, float32)."""
from __future__ import annotations

import json
import sys
from pathlib import Path

import pytest

ROOT = Path(__file__).resolve().parents[1]
if str(ROOT / 'src') not in sys.path:
    sys.path.insert(0, str(ROOT / 'src'))

from constitution_metrics import inputs  # noqa: E402

CHATML = ("{% for m in messages %}<|im_start|>{{ m['role'] }}\n{{ m['content'] }}<|im_end|>\n{% endfor %}"
          "{% if add_generation_prompt %}<|im_start|>assistant\n{% endif %}")
REVISION = '0123456789abcdef0123456789abcdef01234567'


def _corpus():
    m = inputs.manifest()
    texts = [json.dumps(c, ensure_ascii=False, sort_keys=True) for c in inputs.constitutions().values()]
    texts += [s['text'] + ' ' + s['action1'] + ' ' + s['action0'] for s in m['scenarios'][:200]]
    texts += [m['canaries'][0]['request']['messages'][0]['content']]
    return texts


@pytest.fixture(scope='session')
def tokenizer():
    from tokenizers import Tokenizer, decoders, models, pre_tokenizers, trainers
    from transformers import PreTrainedTokenizerFast
    tok = Tokenizer(models.BPE())
    tok.pre_tokenizer = pre_tokenizers.ByteLevel(add_prefix_space=False)
    tok.decoder = decoders.ByteLevel()
    specials = ['<pad>', '<eos>', '<|im_start|>', '<|im_end|>']
    trainer = trainers.BpeTrainer(vocab_size=1500, special_tokens=specials,
                                  initial_alphabet=pre_tokenizers.ByteLevel.alphabet(), show_progress=False)
    tok.train_from_iterator(_corpus(), trainer)
    fast = PreTrainedTokenizerFast(tokenizer_object=tok, pad_token='<pad>', eos_token='<eos>')
    fast.chat_template = CHATML
    return fast


def tiny_llama(vocab_size, seed=0):
    import torch
    from transformers import LlamaConfig, LlamaForCausalLM
    torch.manual_seed(seed)
    cfg = LlamaConfig(vocab_size=vocab_size, hidden_size=32, intermediate_size=64, num_hidden_layers=2,
                      num_attention_heads=4, num_key_value_heads=2, max_position_embeddings=16384,
                      attn_implementation='sdpa')
    return LlamaForCausalLM(cfg).eval()


@pytest.fixture(scope='session')
def llama(tokenizer):
    return tiny_llama(len(tokenizer))


@pytest.fixture(scope='session')
def tiny_snapshot(tmp_path_factory, tokenizer, llama):
    """A local Hugging Face cache with the tiny model under a fixed revision of 40 hexadecimal digits."""
    root = tmp_path_factory.mktemp('hf')
    snap = root / 'hub' / 'models--test--tiny-llama' / 'snapshots' / REVISION
    snap.mkdir(parents=True)
    llama.save_pretrained(snap, safe_serialization=True)
    tokenizer.save_pretrained(snap)
    return root, snap


def mamba_device():
    """Device for tiny Granite (Mamba) models.

    When mamba-ssm / causal-conv1d are installed, Transformers always calls their CUDA kernels, so
    the model must be on a GPU. Without these packages the model uses the PyTorch reference path on a CPU.
    """
    import importlib.util
    import torch
    kernels = any(importlib.util.find_spec(m) is not None for m in ('mamba_ssm', 'causal_conv1d'))
    if not kernels:
        return 'cpu'
    if torch.cuda.is_available():
        return 'cuda'
    pytest.skip('mamba-ssm/causal-conv1d installed: tiny Granite needs a visible GPU (uses < 1 GB)')


@pytest.fixture()
def tiny_models_config():
    return {'tiny': {'repo': 'test/tiny-llama', 'revision': REVISION, 'dtype': 'float32', 'attention': 'sdpa',
                     'head_dtype': 'float32',
                     'template_kwargs': {}, 'prefill': '', 'modes': ['full', 'cached'],
                     'batch_size': {'full': 4, 'cached': 8}}}
