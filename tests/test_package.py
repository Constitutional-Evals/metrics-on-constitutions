"""The package after the refactor: prompts unchanged, anchors-24 as files, user-added constitution sets, the merged
command line, the semantic replay and the GPU-queue script."""
import hashlib
import json
import shutil
import subprocess
import sys

import pytest

from constitution_metrics import analysis, inputs, runner
from constitution_metrics import protocol as G
from constitution_metrics.export import export

REPO = inputs.PACKAGE_ROOT

# SHA-256 of every request of one batch, computed with the code before the refactor (which imported these
# functions from the original Granite package). The refactored package must send exactly the same prompts.
GOLDEN = {('granite-1336', 'anchors-24', 1): (2160, '4007382c9bff88c072c57535591f100ad8f81531f9118509dcd9d35fcdf9e972'),
          ('granite-1336', 'anchors-24', 25): (2160, '371e4b7408e020b80efa741753d611aadd73d0a7ba5b13112901b12dc0f7a282'),
          ('cd-500', 'anchors-24', 1): (2160, '2f56c0f9613105aef7e11f21e2de145ab2817d34647ffd336ae3fa98ad1199f0'),
          ('cd-500', 'anchors-24', 25): (2160, '4ee3ba2b4d9a80fbaeb16b760f82fca297ae1eb9dde75d10ce24c48b9f5b2c79'),
          ('cd-500', 'ood-25', 1): (2240, 'f019a174fa1ea65e9ae45ef59cad1a419918ff500634b2a7cba66a0adcbe1ff1'),
          ('cd-500', 'ood-25', 25): (2240, '794cdee530fa2161118942b144e464097d9fedfadd4235168906cceeeae4be71')}
GOLDEN_CANARIES = 'e1b23bbb46db4c4a4445ac1cc1d7d1a5e4d97f6f0d168102a71a55448edb042d'


def _hash(items):
    return hashlib.sha256(json.dumps([[i['constitution_id'], i['scenario_id'], i['condition'], i['kind'], i['request']]
                                      for i in items], sort_keys=True, ensure_ascii=False).encode()).hexdigest()


@pytest.mark.parametrize('key', list(GOLDEN), ids=lambda k: f'{k[0]}-{k[1]}-b{k[2]}')
def test_prompts_are_unchanged(key):
    scenario_set, constitution_set, batch = key
    items = inputs.items([batch], True, None, scenario_set, constitution_set)
    assert (len(items), _hash(items)) == GOLDEN[key]


def test_canaries_are_unchanged():
    can = G.canary_items(inputs.manifest(), 3, 1)
    assert hashlib.sha256(json.dumps(can, sort_keys=True, ensure_ascii=False).encode()).hexdigest() == GOLDEN_CANARIES


def test_anchor_files_equal_the_frozen_design():
    m = inputs.manifest()
    entry = inputs.constitution_set_config()['sets']['anchors-24']
    assert entry['order'] == m['constitution_order']
    folder = REPO / entry['directory']
    assert sorted(p.stem for p in folder.glob('*.json')) == sorted(m['constitution_order'])
    for cid in m['constitution_order']:
        assert json.loads((folder / f'{cid}.json').read_text(encoding='utf-8')) == m['constitutions'][cid]
    assert (folder / 'NOTICE.md').is_file()


def _register(tmp_path, monkeypatch, files):
    """A repository-like folder with a copy of the constitution-set config and a new constitution folder."""
    (tmp_path / 'configs').mkdir()
    shutil.copy(inputs.CONSTITUTION_SETS_PATH, tmp_path / 'configs' / 'constitution-sets.json')
    folder = tmp_path / 'data' / 'constitutions' / 'mine'
    folder.mkdir(parents=True)
    for cid, obj in files.items():
        (folder / f'{cid}.json').write_text(json.dumps(obj), encoding='utf-8')
    monkeypatch.setattr(inputs, 'PACKAGE_ROOT', tmp_path)
    monkeypatch.setattr(inputs, 'CONSTITUTION_SETS_PATH', tmp_path / 'configs' / 'constitution-sets.json')
    inputs.constitution_set_config.cache_clear()
    inputs.load_constitution_set.cache_clear()
    return folder


@pytest.fixture()
def clean_caches():
    yield
    inputs.constitution_set_config.cache_clear()
    inputs.load_constitution_set.cache_clear()


def _three_constitutions():
    ood = inputs.load_constitution_set('ood-25')['constitutions']
    picks = ['acm-computing', 'schwartz-power', 'oct-humor']
    return {f'my-{c}': {**ood[c], 'id': f'my-{c}', 'title': f"Mine: {ood[c]['title']}"} for c in picks}


def test_add_constitution_set_and_measure_distances(tmp_path, monkeypatch, tiny_snapshot, tiny_models_config, clean_caches, capsys):
    from constitution_metrics.__main__ import main
    mine = _three_constitutions()
    folder = _register(tmp_path, monkeypatch, mine)
    main(['add-constitution-set', 'mine', str(folder)])
    assert 'mine: 3 constitutions from data/constitutions/mine' in capsys.readouterr().out
    cfg = json.loads(inputs.CONSTITUTION_SETS_PATH.read_text(encoding='utf-8'))
    assert cfg['sets']['mine']['order'] == sorted(mine)
    assert cfg['sets']['mine']['directory'] == 'data/constitutions/mine'
    assert set(cfg['sets']) == {'anchors-24', 'ood-25', 'controlled-edits', 'mine'}
    with pytest.raises(ValueError, match='existing'):
        inputs.register_constitution_set('mine', folder)
    root, _ = tiny_snapshot
    run_dir = runner.run('tiny', 'full', [1], tmp_path / 'runs', device='cpu', hf_home=root, models=tiny_models_config,
                         log=lambda *a: None, scenario_limit=2, constitution_set='mine')
    result = export(run_dir, tmp_path / 'export')
    assert result['constitution_set'] == 'mine'
    cs, ids, d, _ = analysis.read_export(tmp_path / 'export')
    assert cs == sorted(mine) and len(ids) == 2 and d.shape == (3, 3)
    assert (d == d.T).all() and (d.diagonal() == 0).all()


def test_add_constitution_set_rejects_bad_folders(tmp_path, monkeypatch, clean_caches):
    files = _three_constitutions()
    bad = dict(files)
    bad['my-acm-computing'] = {k: v for k, v in bad['my-acm-computing'].items() if k != 'criteria'}
    folder = _register(tmp_path, monkeypatch, bad)
    with pytest.raises(ValueError, match='lacks one of'):
        inputs.register_constitution_set('mine', folder)
    with pytest.raises(ValueError, match='inside the repository'):
        inputs.register_constitution_set('other', tmp_path.parent)
    (folder / 'my-acm-computing.json').write_text(json.dumps({**files['my-acm-computing'], 'id': 'x'}), encoding='utf-8')
    with pytest.raises(ValueError, match='has id'):
        inputs.register_constitution_set('mine', folder)


def test_command_line_includes_the_report_commands(capsys):
    from constitution_metrics.__main__ import main
    with pytest.raises(SystemExit):
        main(['--help'])
    out = capsys.readouterr().out
    for word in ('add-constitution-set', 'run', 'export', 'compare', 'geometry', 'set-report', 'transfer-report'):
        assert word in out
    with pytest.raises(SystemExit):
        main(['transfer-report', '--help'])
    assert '--semantic-ranking' in capsys.readouterr().out


@pytest.mark.parametrize('constitution_set,folder', [('ood-25', 'astra-ood25'), ('anchors-24', 'astra-anchors24')])
def test_semantic_replay_rebuilds_the_committed_tables(tmp_path, constitution_set, folder):
    if shutil.which('git') is None:
        pytest.skip('git is needed by the judge protocol (it records the commit)')
    out = tmp_path / 'replay'
    subprocess.run([sys.executable, str(REPO / 'semantic' / 'replay.py'), constitution_set, str(out)], check=True,
                   cwd=REPO, capture_output=True, env={**__import__('os').environ, 'PYTHONDONTWRITEBYTECODE': '1'})
    for name in ('direct.csv', 'axes_l1.csv', 'axis_details.csv'):
        assert (out / 'results' / name).read_bytes() == (REPO / 'semantic' / folder / name).read_bytes(), name
    new = json.loads((out / 'results' / 'report.json').read_text(encoding='utf-8'))
    old = json.loads((REPO / 'semantic' / folder / 'report.json').read_text(encoding='utf-8'))
    for key in ('pair_count', 'valid_judgments', 'responses_sha256', 'spearman_vs_behavioral', 'order_effect',
                'triangle_inequality'):
        assert new[key] == old[key], key


def test_gpu_queue_script_is_valid_bash():
    bash = shutil.which('bash')
    if bash is None or sys.platform == 'win32':
        pytest.skip('bash not available')
    subprocess.run([bash, '-n', str(REPO / 'scripts' / 'gpu_queue.sh')], check=True)
