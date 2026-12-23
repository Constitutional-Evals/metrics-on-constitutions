import re

from constitution_metrics import inputs, runner


def test_models_config():
    models = runner.load_models()
    assert len(models) == 7
    for key, e in models.items():
        assert re.fullmatch('[0-9a-f]{40}', e['revision']), key
        assert e['dtype'] == 'bfloat16' and e['head_dtype'] == 'float32'
        # Gemma 4 uses eager attention: on the GPU, full-sequence SDPA gave wrong next-token
        # distributions for some prompts, while eager attention and cached-mode SDPA agreed.
        assert e['attention'] == ('eager' if key.startswith('gemma-4') else 'sdpa'), key
        assert set(e['batch_size']) == set(e['modes']) and set(e['modes']) <= {'full', 'cached'}
    assert models['granite-4.0-h-micro']['modes'] == ['full']


def test_character_models_config():
    models = runner.load_models(runner.CHARACTER_MODELS_PATH)
    bases = [k for k in models if '+' not in k]
    assert bases == ['llama-3.1-8b', 'qwen-2.5-7b', 'gemma-3-4b', 'olmo-2-7b']
    assert models['llama-3.1-8b'] == {**runner.load_models()['llama-3.1-8b'], 'dtype': 'float32'}
    personas = set(inputs.aligned_ids('oct-personas'))
    for key, e in models.items():
        assert re.fullmatch('[0-9a-f]{40}', e['revision']) and e['dtype'] == e['head_dtype'] == 'float32', key
        base, _, persona = key.partition('+')
        if persona:
            a = e['adapter']
            assert a['persona'] == persona and persona in personas and re.fullmatch('[0-9a-f]{40}', a['revision'])
            assert {k: v for k, v in e.items() if k != 'adapter'} == models[base]
            assert [p['weight'] for p in a['parts']] == ([1.0, 0.25] if base == 'olmo-2-7b' else [1.0])
    assert len(models) == 4 + 3 * 10 + 11


def test_float32_models_config():
    models = runner.load_models(inputs.PACKAGE_ROOT / 'configs' / 'models-float32.json')
    assert list(models) == ['llama-3.1-8b', 'gemma-4-12b', 'phi-4']
    assert all(e == {**runner.load_models()[k], 'dtype': 'float32'} for k, e in models.items())
