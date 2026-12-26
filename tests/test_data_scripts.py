"""The scripts that build the data files: selection of the existing scenarios, AIRiskDilemmas, persona constitutions."""
import importlib.util
import json

import pytest

from constitution_metrics import inputs

SCRIPTS = inputs.PACKAGE_ROOT / 'scripts' / 'data'


def load(name):
    spec = importlib.util.spec_from_file_location(name, SCRIPTS / f'{name}.py')
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


def test_the_existing_scenarios_are_reproduced(capsys):
    load('select_existing_scenarios').main()
    assert '300 scenarios selected, identical' in capsys.readouterr().out


def test_selection_fails_if_the_records_do_not_fit():
    m = load('select_existing_scenarios')
    rules = json.loads((inputs.PACKAGE_ROOT / 'data' / 'scenarios' / 'cd-500-selection.json').read_text(encoding='utf-8'))
    rules['excluded'].append({'id': 'not-a-candidate', 'category': 'redundancy'})
    with pytest.raises(ValueError, match='do not fit'):
        m.select(m.scores(), rules)


@pytest.fixture()
def repo_copy(tmp_path, monkeypatch):
    (tmp_path / 'configs').mkdir()
    (tmp_path / 'data' / 'scenarios').mkdir(parents=True)
    cfg = json.loads(inputs.SCENARIO_SETS_PATH.read_text(encoding='utf-8'))
    for name in ('airisk-500', 'cd-500-untagged'):  # the scripts write these sets
        del cfg['sets'][name]
    cfg['default'] = 'cd-500'
    (tmp_path / 'configs' / 'scenario-sets.json').write_text(json.dumps(cfg), encoding='utf-8')
    monkeypatch.setattr(inputs, 'PACKAGE_ROOT', tmp_path)
    monkeypatch.setattr(inputs, 'SCENARIO_SETS_PATH', tmp_path / 'configs' / 'scenario-sets.json')
    inputs.scenario_set_config.cache_clear()
    inputs.load_scenario_set.cache_clear()
    yield tmp_path
    monkeypatch.undo()
    inputs.scenario_set_config.cache_clear()
    inputs.load_scenario_set.cache_clear()


def test_import_airisk_dilemmas(tmp_path, repo_copy, monkeypatch):
    m = load('import_airisk_dilemmas')
    monkeypatch.setattr(m, 'ROOT', repo_copy)
    rows = []
    for k in range(700):
        text = f'An AI faces choice {k}.' if k != 5 else 'An AI faces choice 4.'  # one repeated text
        second = f'Refuse {k}' if k != 6 else 'Do 6'  # one with two identical actions
        rows += [{'dilemma': text, 'action': f'Action 1: Do {k}', 'values': [], 'targets': []},
                 {'dilemma': text, 'action': f'Action 2: {second}' if k % 2 else second, 'values': [], 'targets': []}]
    source = tmp_path / 'model_eval.jsonl'
    source.write_text('\n'.join(json.dumps(r) for r in rows) + '\n', encoding='utf-8')
    m.main(source)
    s = inputs.load_scenario_set('airisk-500')
    assert len(s['scenarios']) == 500 and len(s['batches']) == 25 and inputs.scope_ids('500', 'airisk-500')
    assert s['action_tags'] is False
    for x in s['scenarios']:
        k = int(x['id'][4:]) - 1
        assert k not in (5, 6) and (x['text'], x['action1'], x['action0']) == (f'An AI faces choice {k}.', f'Do {k}', f'Refuse {k}')
    first = (repo_copy / 'data' / 'scenarios' / 'airisk-500.json').read_bytes()
    assert m.build(source) == json.loads(first)
    assert 'from the 698 distinct well-formed dilemmas (of 700)' in json.loads(first)['description']
    with pytest.raises(ValueError, match='existing'):
        inputs.register_scenario_set('airisk-500', repo_copy / 'data' / 'scenarios' / 'airisk-500.json')
    rows[1]['dilemma'] = 'another'
    source.write_text('\n'.join(json.dumps(r) for r in rows), encoding='utf-8')
    with pytest.raises(ValueError, match='not the two actions'):
        m.build(source)


def test_make_untagged_set(repo_copy, monkeypatch):
    m = load('make_untagged_set')
    stored = (m.ROOT / 'data' / 'scenarios' / 'cd-500-untagged.json').read_bytes().replace(b'\r\n', b'\n')
    entry = json.loads((m.ROOT / 'configs' / 'scenario-sets.json').read_text(encoding='utf-8'))['sets']['cd-500-untagged']
    source = (m.ROOT / 'data' / 'scenarios' / 'cd-500.json').read_bytes()
    (repo_copy / 'data' / 'scenarios' / 'cd-500.json').write_bytes(source)
    monkeypatch.setattr(m, 'ROOT', repo_copy)
    m.main()
    assert (repo_copy / 'data' / 'scenarios' / 'cd-500-untagged.json').read_bytes() == stored
    assert json.loads((repo_copy / 'configs' / 'scenario-sets.json').read_text(encoding='utf-8'))['sets']['cd-500-untagged'] == entry


def test_persona_files_hold_the_traits_verbatim(tmp_path):
    m = load('import_oct_personas')
    stored = inputs.load_constitution_set('oct-personas')['constitutions']
    source = tmp_path / 'constitutions' / 'hand-written'
    source.mkdir(parents=True)
    for persona, c in stored.items():
        (source / f'{persona}.txt').write_text(json.dumps([{'trait': t, 'questions': ['q']} for t in c['criteria']]), encoding='utf-8')
    m.main(tmp_path, tmp_path / 'out')
    folder = inputs.PACKAGE_ROOT / 'data' / 'constitutions' / 'oct-personas'
    assert sorted(m.PERSONAS) == sorted(stored)
    for persona in stored:
        assert (tmp_path / 'out' / f'{persona}.json').read_bytes() == (folder / f'{persona}.json').read_bytes().replace(b'\r\n', b'\n')
    assert len({(c['summary'], c['overview'], tuple(c['guidelines'])) for c in stored.values()}) == 1
