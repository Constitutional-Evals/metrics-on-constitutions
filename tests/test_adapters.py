"""LoRA adapters of character-trained models, on the four architectures of configs/character-models.json."""
import json

import pytest
import torch

from constitution_metrics import adapters, engine, runner

COMMON = dict(vocab_size=300, hidden_size=32, intermediate_size=64, num_hidden_layers=2, num_attention_heads=4, num_key_value_heads=2)
TARGETS = ('q_proj', 'k_proj', 'v_proj', 'o_proj', 'gate_proj', 'up_proj', 'down_proj')


def build(arch, dtype=torch.float32):
    from transformers import AutoModelForCausalLM, Gemma3Config, LlamaConfig, Olmo2Config, Qwen2Config
    torch.manual_seed(0)
    if arch == 'gemma3':  # multimodal: the vision tower also has layers.N.self_attn.q_proj
        cfg = Gemma3Config(text_config={**COMMON, 'head_dim': 8, 'sliding_window': 8, 'query_pre_attn_scalar': 8},
                           vision_config=dict(hidden_size=16, intermediate_size=32, num_hidden_layers=2, num_attention_heads=2, image_size=28, patch_size=14),
                           mm_tokens_per_image=4)
    else:
        cfg = {'llama': LlamaConfig, 'qwen2': Qwen2Config, 'olmo2': Olmo2Config}[arch](**COMMON)
    return AutoModelForCausalLM.from_config(cfg, attn_implementation='eager', dtype=dtype).eval()


def language_layers(model):
    return {n: m for n, m in model.named_modules() if isinstance(m, torch.nn.Linear) and n.split('.')[-1] in TARGETS
            and '.layers.' in n and 'vision' not in n}


def write_adapter(folder, model, seed, r=4, alpha=8, rename=lambda n: n, more=None, **settings):
    from safetensors.torch import save_file
    torch.manual_seed(seed)
    tensors = {}
    for n, m in language_layers(model).items():
        tensors[f'base_model.model.{rename(n)}.lora_A.weight'] = torch.randn(r, m.in_features) * .1
        tensors[f'base_model.model.{rename(n)}.lora_B.weight'] = torch.randn(m.out_features, r) * .1
    folder.mkdir(parents=True)
    save_file({**(more or {}), **tensors}, folder / 'adapter_model.safetensors')
    cfg = {'peft_type': 'LORA', 'r': r, 'lora_alpha': alpha, 'bias': 'none', 'target_modules': list(TARGETS), 'use_rslora': False, **settings}
    (folder / 'adapter_config.json').write_text(json.dumps(cfg), encoding='utf-8')
    return tensors


def change(model, name):
    """The adapter's part of one layer as a weight matrix."""
    layer = model.get_submodule(name)
    return layer.b @ layer.a


@pytest.mark.parametrize('arch', ['llama', 'qwen2', 'olmo2', 'gemma3'])
def test_attach_adds_the_scaled_product(tmp_path, arch):
    model, merged = build(arch), build(arch)
    names = list(language_layers(model))
    before = {n: p.clone() for n, p in model.named_parameters()}
    # Adapters saved by older library versions name the language model differently; only the layer path matters.
    old_name = lambda n: n.replace('model.language_model.', 'language_model.model.')
    t = write_adapter(tmp_path / 'a', model, 1, rename=old_name)
    assert adapters.attach(model, [(tmp_path / 'a', 1.0)]) == len(names) == 2 * len(TARGETS)
    for n in names:
        k = f'base_model.model.{old_name(n)}.lora_'
        delta = 2.0 * t[k + 'B.weight'] @ t[k + 'A.weight']
        torch.testing.assert_close(change(model, n), delta)
        with torch.no_grad():
            merged.get_submodule(n).weight += delta
    after = {n.replace('.base.', '.'): p for n, p in model.named_parameters()}
    assert set(after) == set(before) and all(torch.equal(after[n], before[n]) for n in before)  # no weight is changed
    ids = torch.randint(5, 200, (3, 12))
    last = torch.tensor([11, 11, 11])
    full = engine.forward_last_logits(model, ids, torch.ones_like(ids), last)
    torch.testing.assert_close(full, engine.forward_last_logits(merged, ids, torch.ones_like(ids), last), atol=1e-4, rtol=1e-4)
    prompts = [{'input_ids': [7, 8, 9, 10, 11, *row]} for row in ids.tolist()]
    cached, _ = engine.score_cached(model, prompts, [[0, 1, 2]], 2, 0)
    for a, b in zip(engine.score_full(model, prompts, 2, 0), cached):
        torch.testing.assert_close(a, b, atol=1e-4, rtol=1e-4)


@pytest.mark.parametrize('first', ['vision_tower', 'zz_vision_tower'])  # stored before or after the language model
def test_vision_tower_weights_are_left_out(tmp_path, first):
    """The Gemma 3 adapters hold q_proj, k_proj and v_proj of the vision tower under the same layer numbers, and no
    gate_proj or up_proj."""
    model, plain = build('gemma3'), build('gemma3')
    vision = {f'base_model.model.{first}.vision_model.encoder.layers.{k}.self_attn.{p}.lora_{s}.weight': torch.ones(4, 16) if s == 'A' else torch.ones(16, 4)
              for k in range(2) for p in ('q_proj', 'k_proj', 'v_proj') for s in 'AB'}
    write_adapter(tmp_path / 'a', model, 1, more=vision)
    write_adapter(tmp_path / 'b', plain, 1)
    names = list(language_layers(model))
    assert adapters.attach(model, [(tmp_path / 'a', 1.0)]) == adapters.attach(plain, [(tmp_path / 'b', 1.0)]) == len(names)
    assert all(torch.equal(change(model, n), change(plain, n)) for n in names)


def test_two_tensors_for_one_layer_are_rejected(tmp_path):
    model = build('llama')
    write_adapter(tmp_path / 'a', model, 1, more={'base_model.model.other.layers.0.self_attn.q_proj.lora_A.weight': torch.ones(4, 32)})
    with pytest.raises(ValueError, match='Two adapter tensors'):
        adapters.attach(model, [(tmp_path / 'a', 1.0)])


def test_two_parts_are_combined_like_the_training_code(tmp_path):
    """(sum s_i B_i)(sum s_i A_i) with s_i = sqrt(weight_i alpha_i / r_i), as PEFT's 'linear' combination."""
    model = build('llama')
    names = list(language_layers(model))
    a, b = write_adapter(tmp_path / 'dpo', model, 1), write_adapter(tmp_path / 'sft', model, 2, alpha=4)
    adapters.attach(model, [(tmp_path / 'dpo', 1.0), (tmp_path / 'sft', 0.25)])
    s1, s2 = 2 ** .5, .25 ** .5
    for n in names:
        k = f'base_model.model.{n}.lora_'
        delta = (s1 * a[k + 'B.weight'] + s2 * b[k + 'B.weight']) @ (s1 * a[k + 'A.weight'] + s2 * b[k + 'A.weight'])
        torch.testing.assert_close(change(model, n), delta)


def test_small_changes_survive_bf16(tmp_path):
    """A change far below the spacing of the bf16 weights would vanish in a merged weight."""
    model = build('llama', torch.bfloat16)
    x = torch.randn(4, 32, dtype=torch.bfloat16)
    name = 'model.layers.0.self_attn.q_proj'
    layer = model.get_submodule(name)
    t = write_adapter(tmp_path / 'a', model, 1, alpha=4e-4)
    k = f'base_model.model.{name}.lora_'
    delta = 1e-4 * t[k + 'B.weight'] @ t[k + 'A.weight']
    assert ((layer.weight.float() + delta).to(torch.bfloat16) == layer.weight).float().mean() > .95
    adapters.attach(model, [(tmp_path / 'a', 1.0)])
    torch.testing.assert_close(model.get_submodule(name).b @ model.get_submodule(name).a, delta)
    assert model.get_submodule(name)(x).dtype == torch.bfloat16


@pytest.mark.parametrize('dtype', [torch.float32, torch.bfloat16])
@pytest.mark.parametrize('parts', [[1.0], [1.0, 0.25]])
def test_attach_equals_peft(tmp_path, parts, dtype):
    peft = pytest.importorskip('peft')
    model = build('llama', dtype)
    folders = []
    for k, w in enumerate(parts):
        write_adapter(tmp_path / str(k), model, k)
        folders.append((tmp_path / str(k), w))
    ours = build('llama', dtype)
    adapters.attach(ours, folders)
    theirs = peft.PeftModel.from_pretrained(model, str(folders[0][0]), adapter_name='a0')
    if len(parts) > 1:
        theirs.load_adapter(str(folders[1][0]), adapter_name='a1')
        theirs.add_weighted_adapter(['a0', 'a1'], parts, 'both', combination_type='linear')
        theirs.set_adapter('both')
    ids = torch.randint(5, 200, (2, 16))
    tol = 1e-4 if dtype == torch.float32 else 2e-2  # bf16 activations have 8 significant bits
    torch.testing.assert_close(ours(input_ids=ids).logits.float(), theirs(input_ids=ids).logits.float(), atol=tol, rtol=tol)


def test_unsupported_or_ill_fitting_adapters_are_rejected(tmp_path):
    model = build('llama')
    write_adapter(tmp_path / 'dora', model, 1, use_dora=True)
    with pytest.raises(ValueError, match='Unsupported'):
        adapters.attach(model, [(tmp_path / 'dora', 1.0)])
    write_adapter(tmp_path / 'a', model, 1, rename=lambda n: n.replace('layers.1', 'layers.7'))
    before = {n: p.clone() for n, p in model.named_parameters()}
    with pytest.raises(ValueError, match='matches 0 modules'):
        adapters.attach(model, [(tmp_path / 'a', 1.0)])
    assert all(torch.equal(p, before[n]) for n, p in model.named_parameters())


def test_an_adapter_run_records_the_adapter(tmp_path, tiny_snapshot, tiny_models_config, llama):
    from constitution_metrics.export import export, read_checkpoint
    root, _ = tiny_snapshot
    revision = 'a' * 40
    source = {'repo': 'test/personas', 'revision': revision}
    write_adapter(root / 'hub' / 'models--test--personas' / 'snapshots' / revision / 'humor', llama, 3)
    cfg = {'models': tiny_models_config, 'adapter_sets': [{'base': 'tiny', 'parts': [{'subfolder': '{persona}', 'weight': 1.0}], 'adapters': {'humor': source}}]}
    path = tmp_path / 'models.json'
    path.write_text(json.dumps(cfg), encoding='utf-8')
    models = runner.load_models(path)
    assert list(models) == ['tiny', 'tiny+humor']
    out = {}
    for key in models:
        run_dir = runner.run(key, 'full', [1], tmp_path / 'runs', device='cpu', hf_home=root, models=models, log=lambda *a: None,
                             scenario_limit=2, constitution_set='oct-personas', baseline_only=True)
        out[key] = export(run_dir, tmp_path / key)
    spec, _ = read_checkpoint(tmp_path / 'runs' / out['tiny+humor']['run_id'])
    assert set(spec['lock']['adapter'][0]['files']) == {'adapter_config.json', 'adapter_model.safetensors'}
    assert out['tiny+humor']['model']['adapter']['persona'] == 'humor' and 'adapter' not in out['tiny']['model']
    a, b = ((tmp_path / k / 'baseline.csv').read_text(encoding='utf-8') for k in models)
    assert a != b
