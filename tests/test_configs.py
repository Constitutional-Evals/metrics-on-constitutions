import json
import re

from constitution_metrics import analysis, inputs, runner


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


def test_pilot_config():
    cfg = json.loads(analysis.PILOT_PATH.read_text(encoding='utf-8'))
    models = runner.load_models()
    for key, runs in cfg['runs'].items():
        for r in runs:
            assert r['mode'] in models[key]['modes']
            for name in inputs.scenario_set_names():
                inputs.parse_batches(r['batches'], name)
        assert {(r['mode'], r['replicate']) for r in runs} >= {('full', 'A'), ('full', 'B')}
    assert cfg['cached_thresholds'] == {'max_abs_dq': 0.01, 'mean_abs_dq': 0.002, 'min_D_A_spearman': 0.99}
