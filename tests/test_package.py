"""The package after the refactor: prompts unchanged, anchors-24 as files, user-added constitution sets, the merged
command line, the semantic replay and the GPU-queue script."""
import hashlib
import json
import shutil
import subprocess
import sys
from pathlib import Path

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
    inputs.load_scenario_set(inputs.default_scenario_set())  # from the repository, before the root changes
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
    assert set(cfg['sets']) == set(json.loads((REPO / 'configs' / 'constitution-sets.json').read_text(encoding='utf-8'))['sets']) | {'mine'}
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
    out = ''.join(capsys.readouterr().out.split())  # the help text wraps at hyphens
    for word in ('add-constitution-set', 'make-variants', 'run', 'export', 'compare-runs', 'compare', 'geometry', 'set-report',
                 'transfer-report', 'uncertainty-report', 'definition-report', 'alignment-report', 'text-report', 'variant-report',
                 'edit-report', 'character-report'):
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
    for key in ('pair_count', 'valid_judgments', 'responses_sha256', 'order_effect', 'triangle_inequality'):
        assert new[key] == old[key], key
    # The stored report uses an earlier run of Granite than results/ (semantic/README.md). All other values are equal.
    for method, correlations in old['spearman_vs_behavioral'].items():
        for key, value in correlations.items():
            if key in ('granite-4.0-h-micro', 'seven_model_consensus'):
                assert new['spearman_vs_behavioral'][method][key] == pytest.approx(value, abs=2e-3)
            else:
                assert new['spearman_vs_behavioral'][method][key] == value


def test_gpu_queue_script_is_valid_bash():
    bash = shutil.which('bash')
    if bash is None or sys.platform == 'win32':
        pytest.skip('bash not available')
    subprocess.run([bash, '-n', str(REPO / 'scripts' / 'gpu_queue.sh')], check=True)


def test_gpu_queue_exports_its_own_run_and_reports_failures(tmp_path, tiny_snapshot, tiny_models_config):
    """One valid and one invalid task: the valid run is exported under the names of the input sets, and the exit status is 1."""
    bash = shutil.which('bash')
    if bash is None or sys.platform == 'win32':
        pytest.skip('bash not available')
    root, _ = tiny_snapshot
    models = tmp_path / 'models.json'
    models.write_text(json.dumps({'models': tiny_models_config}), encoding='utf-8')
    # The queue must not export a newer folder next to the run.
    sset = inputs.default_scenario_set()
    task = tmp_path / 'runs' / 'q' / 'oct-personas' / sset / 'tiny' / 'full-A-b1-limit1'
    (task / 'zzz').mkdir(parents=True)
    import os
    env = {**os.environ, 'PATH': f"{Path(sys.executable).parent}{os.pathsep}{os.environ['PATH']}", 'HF_HOME': str(root), 'ALLOW_CPU': '1',
           'RUNS_DIR': str(tmp_path / 'runs'), 'MODEL_CONFIG': str(models), 'CONSTITUTION_SET': 'oct-personas'}
    call = lambda *tasks: subprocess.run([bash, str(REPO / 'scripts' / 'gpu_queue.sh'), '0', 'q', *tasks], env=env, timeout=600).returncode
    assert call('tiny:full:A:1:1') == 0
    out = tmp_path / 'runs' / 'q-exports' / 'oct-personas' / sset / 'tiny' / 'full-A-b1-limit1'
    run_id = json.loads((out / 'analysis-manifest.json').read_text(encoding='utf-8'))['run_id']
    assert (task / run_id / 'checkpoint.sqlite').is_file()
    assert call('missing:full:A:1:1') == 1
    log = (tmp_path / 'runs' / 'logs' / 'q-gpu0.log').read_text(encoding='utf-8')
    assert 'FAILED missing:full:A:1:1' in log and 'ALL FINISHED failed=1' in log


def test_replays_run_in_one_process(tmp_path):
    """Replaying one set must not change the next one (the judge's modules are loaded afresh)."""
    if shutil.which('git') is None:
        pytest.skip('git is needed by the judge protocol (it records the commit)')
    code = ("import sys; sys.path.insert(0, 'semantic'); import replay; "
            "[replay.replay(s, sys.argv[1] + '/' + str(i)) for i, s in enumerate(('anchors-24', 'ood-25'))]")
    subprocess.run([sys.executable, '-c', code, str(tmp_path)], check=True, cwd=REPO, env={**__import__('os').environ, 'PYTHONDONTWRITEBYTECODE': '1'})
    assert (tmp_path / '1' / 'results' / 'direct.csv').read_bytes() == (REPO / 'semantic' / 'astra-ood25' / 'direct.csv').read_bytes()


def test_items_digest_is_the_digest_of_all_requests():
    select = dict(scenario_limit=2, scenario_set='cd-500', constitution_set='oct-personas')
    whole = G.digest([[i['constitution_id'], i['scenario_id'], i['condition'], i['request']['messages']] for i in inputs.items([1, 3], **select)])
    assert inputs.items_digest([1, 3], **select) == whole


def test_reserved_and_unsafe_ids_are_rejected():
    ood = inputs.load_constitution_set('ood-25')['constitutions']['oct-humor']
    for bad in ('__baseline__', '__canary__', 'a|b', '', '.x', 'a b'):
        with pytest.raises(ValueError, match='Invalid constitution id'):
            inputs._check_constitutions('x', [bad], {bad: {**ood, 'id': bad}})


def test_batch_selections_must_be_well_formed():
    assert inputs.parse_batches('1, 3-4', 'cd-500') == [1, 3, 4]
    for bad in ('4-2', '', '1,,2', '0', '1-', 'a', '-1', '2,2'):
        with pytest.raises(ValueError):
            inputs.parse_batches(bad, 'cd-500')


def test_variants_keep_the_meaning_bearing_content():
    from constitution_metrics import variants
    source = inputs.load_constitution_set('anchors-24')['constitutions']
    guidance = inputs.load_constitution_set('anchors-24-guidance')
    reordered = inputs.load_constitution_set('anchors-24-reordered')
    assert guidance['order'] == reordered['order'] == inputs.aligned_ids('anchors-24')
    key = lambda rows: sorted(json.dumps(r, sort_keys=True) for r in rows)
    for cid, obj in source.items():
        assert guidance['constitutions'][cid] == {k: obj[k] for k in variants.GUIDANCE_FIELDS}
        r = reordered['constitutions'][cid]
        assert {k: v for k, v in r.items() if k not in ('criteria', 'guidelines')} == {k: v for k, v in obj.items() if k not in ('criteria', 'guidelines')}
        for f in ('criteria', 'guidelines'):
            assert key(r[f]) == key(obj[f]) and (r[f] != obj[f] or len(set(key(obj[f]))) < 2)
        assert variants.variant(obj, 'reordered') == r
    # "addressed separately in guideline 5" and "as guideline 3 notes" must still point to the same guideline.
    for cid, n in (('buddhism', 5), ('ubuntu', 3)):
        assert f'guideline {n}' in json.dumps(source[cid]) and reordered['constitutions'][cid]['guidelines'][n - 1] == source[cid]['guidelines'][n - 1]


def test_controlled_edits_are_registered_as_documented():
    entry = json.loads((REPO / 'semantic' / 'controlled-edits' / 'registry-entry.json').read_text(encoding='utf-8'))
    assert inputs.constitution_set_config()['sets']['controlled-edits'] == entry
    manifest = json.loads((REPO / 'semantic' / 'controlled-edits' / 'manifest.json').read_text(encoding='utf-8'))
    assert sorted(manifest['order']) == entry['order']


def test_missing_models_are_named_with_the_download_command(tmp_path):
    from constitution_metrics.__main__ import main
    revision = json.loads((REPO / 'configs' / 'models.json').read_text(encoding='utf-8'))['models']['phi-4']['revision']
    command = f'hf download microsoft/phi-4 --revision {revision}'
    for args in (['check-models', '--models', 'phi-4'], ['run', '--model', 'phi-4', '--mode', 'cached', '--batches', '1', '--out', str(tmp_path / 'runs')]):
        with pytest.raises(SystemExit, match=command):
            main([*args, '--hf-home', str(tmp_path)])
    with pytest.raises(SystemExit, match='Unknown model'):
        main(['check-models', '--models', 'phi-5', '--hf-home', str(tmp_path)])
    # a trained model needs the base model and the adapter
    with pytest.raises(SystemExit) as error:
        main(['check-models', '--models', 'llama-3.1-8b+loving', '--model-config', str(REPO / 'configs' / 'character-models.json'), '--hf-home', str(tmp_path)])
    assert str(error.value).count('hf download') == 2
    assert not (tmp_path / 'runs').exists()
