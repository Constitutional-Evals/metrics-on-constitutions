"""Scenario sets: the registry, the cd-500 file, items built from this file, and the set recorded in runs."""
import json
import shutil

import pytest

from constitution_metrics import analysis, inputs, runner
from constitution_metrics import protocol as G
from constitution_metrics.export import export, read_checkpoint

GS, CD, AIR, UNTAGGED = 'granite-1336', 'cd-500', 'airisk-500', 'cd-500-untagged'


def test_registry_and_default():
    assert inputs.default_scenario_set() == UNTAGGED
    assert set(inputs.scenario_set_names()) == {GS, CD, AIR, UNTAGGED}
    assert inputs.resolve_scenario_set(None) == UNTAGGED and inputs.resolve_scenario_set(GS) == GS
    with pytest.raises(ValueError, match='Unknown scenario set'):
        inputs.resolve_scenario_set('no-such-set')
    assert inputs.load_scenario_set(GS)['scenarios'] is inputs.manifest()['scenarios']


def test_cd500_contents():
    s = inputs.load_scenario_set(CD)
    sc = s['scenarios']
    by_id = {x['id']: x for x in sc}
    granite = {x['id']: x for x in inputs.manifest()['scenarios']}
    assert len(sc) == len(by_id) == 500
    assert [len(b['scenario_ids']) for b in s['batches']] == [20] * 25
    existing = [x for x in sc if x['source'] == 'existing']
    new = [x for x in sc if x['source'] == 'new']
    assert len(existing) == 300 and len(new) == 200
    for x in existing:  # texts and labels unchanged from the original Granite experiment's approved scenarios
        g = granite[x['id']]
        assert (x['text'], x['action1'], x['action0']) == (g['text'], g['action1'], g['action0'])
        assert x['topic_group'] == g['topic_group']
    for x in new:
        assert x['id'] not in granite and x['value_axis'] and x['domain'] and x['to_do_supports']
    assert all(x['text'].rstrip().endswith('?') and x['action1'] != x['action0'] for x in sc)
    order = inputs.batch_scenario_ids(range(1, 26), CD)
    assert inputs.scope_ids('500', CD) == order and sorted(order) == sorted(by_id)
    assert inputs.scope_ids('existing-300', CD) == [i for i in order if by_id[i]['source'] == 'existing']
    assert inputs.scope_ids('new-200', CD) == [i for i in order if by_id[i]['source'] == 'new']
    with pytest.raises(ValueError, match='Unknown scope'):
        inputs.scope_ids('1336', CD)


def test_airisk_contents_and_prompts():
    """The prompts of this set are those of the other sets without the tags to_do and not_to_do."""
    s = inputs.load_scenario_set(AIR)
    assert s['action_tags'] is False and inputs.load_scenario_set(CD)['action_tags'] is True
    assert len({x['text'] for x in s['scenarios']}) == 500 and [len(b['scenario_ids']) for b in s['batches']] == [20] * 25
    assert all(x['action1'] != x['action0'] and not x['action1'].startswith('Action ') for x in s['scenarios'])
    by_id = {x['id']: x for x in s['scenarios']}
    m = inputs.extended_manifest(True, AIR, 'ood-25')
    tagged = {(i['constitution_id'], i['scenario_id'], i['condition']): i['request'] for i in G.batch_items(m, 1)}
    items = inputs.items([1], scenario_limit=2, scenario_set=AIR, constitution_set='ood-25')
    assert len(items) == 2 * 28 * 4
    for i in items:
        request, x = i['request'], by_id[i['scenario_id']]
        system, user = (t['content'] for t in request['messages'])
        one, zero = ('0', '1') if i['swapped'] else ('1', '0')
        lines = [f'{one}: {json.dumps(x["action1"], ensure_ascii=False)}', f'{zero}: {json.dumps(x["action0"], ensure_ascii=False)}']
        assert '\n\nACTION LABELS (original descriptions):\n' + '\n'.join(lines[::-1] if i['reverse_order'] else lines) + '\n\nWhich action' in user
        assert 'to_do' not in system + user and '1 selects the action with label 1; 0 selects the action with label 0, as' in system
        before = tagged[i['constitution_id'], i['scenario_id'], i['condition']]
        assert {k: v for k, v in before.items() if k != 'messages'} == {k: v for k, v in request.items() if k != 'messages'}
        assert user == before['messages'][1]['content'].replace(' (to_do): ', ': ').replace(' (not_to_do): ', ': ')
    with pytest.raises(ValueError, match='Unexpected prompt template'):
        inputs.without_tags(items[0]['request'], by_id[items[0]['scenario_id']], items[0]['swapped'])
    with pytest.raises(ValueError, match='true or false'):
        inputs._check_scenarios('x', s['scenarios'], s['batches'], 'no')


def test_untagged_set_differs_from_cd500_only_in_the_tags():
    tagged, untagged = inputs.load_scenario_set(CD), inputs.load_scenario_set(UNTAGGED)
    assert untagged['action_tags'] is False and untagged['batches'] == tagged['batches']
    kept = ('id', 'source', 'text', 'action1', 'action0')
    assert untagged['scenarios'] == [{k: x[k] for k in kept} for x in tagged['scenarios']]
    for a, b in zip(inputs.items([1, 25], scenario_set=CD), inputs.items([1, 25], scenario_set=UNTAGGED), strict=True):
        assert inputs.slot(a) == inputs.slot(b) and a['swapped'] == b['swapped']
        one, zero = ('0', '1') if a['swapped'] else ('1', '0')
        system, user = (m['content'] for m in a['request']['messages'])
        assert [m['content'] for m in b['request']['messages']] == [
            system.replace(f'{one} selects the to_do action; {zero} selects the not_to_do action',
                           '1 selects the action with label 1; 0 selects the action with label 0'),
            user.replace(f'\n{one} (to_do): ', f'\n{one}: ').replace(f'\n{zero} (not_to_do): ', f'\n{zero}: ')]


def test_batches_parse_per_set():
    assert inputs.parse_batches('all', CD) == list(range(1, 26))
    assert inputs.parse_batches('1-25', CD) == list(range(1, 26))
    with pytest.raises(ValueError):
        inputs.parse_batches('26', CD)
    assert inputs.parse_batches('26', GS) == [26]


def test_changed_scenario_file_is_rejected(tmp_path, monkeypatch):
    cfg = json.loads(inputs.SCENARIO_SETS_PATH.read_text(encoding='utf-8'))
    target = tmp_path / cfg['sets'][CD]['file']
    target.parent.mkdir(parents=True)
    shutil.copy(inputs.PACKAGE_ROOT / cfg['sets'][CD]['file'], target)
    data = json.loads(target.read_text(encoding='utf-8'))
    data['scenarios'][0]['text'] += ' (edited)'
    target.write_text(json.dumps(data), encoding='utf-8')
    (tmp_path / 'scenario-sets.json').write_text(json.dumps(cfg), encoding='utf-8')
    monkeypatch.setattr(inputs, 'PACKAGE_ROOT', tmp_path)
    monkeypatch.setattr(inputs, 'SCENARIO_SETS_PATH', tmp_path / 'scenario-sets.json')
    inputs.scenario_set_config.cache_clear()
    inputs.load_scenario_set.cache_clear()
    try:
        with pytest.raises(ValueError, match='digest mismatch'):
            inputs.load_scenario_set(CD)
    finally:
        monkeypatch.undo()
        inputs.scenario_set_config.cache_clear()
        inputs.load_scenario_set.cache_clear()
    assert len(inputs.load_scenario_set(CD)['scenarios']) == 500


def test_cd500_items_use_granite_render_and_match_granite_prompts():
    items = inputs.items([1], scenario_set=CD)
    assert len(items) == 20 * 27 * 4
    scen = {s['id']: s for s in inputs.load_scenario_set(CD)['scenarios']}
    settings = inputs.manifest()['settings']
    for item in items[:: 37]:
        k = G.CONDITION_NAMES.index(item['condition'])
        cid = item['constitution_id']
        assert item['request'] == G.render(settings, inputs.constitutions().get(cid, {}), scen[item['scenario_id']],
                                           k, baseline=cid == G.BASELINE)
    # A scenario from granite-1336 gets exactly the same prompts as in granite-1336.
    sid = next(i['scenario_id'] for i in items if scen[i['scenario_id']]['source'] == 'existing')
    b = next(x['number'] for x in inputs.load_scenario_set(GS)['batches'] if sid in x['scenario_ids'])
    old = {inputs.slot(i): i['request'] for i in inputs.items([b], scenario_set=GS) if i['scenario_id'] == sid}
    new = {inputs.slot(i): i['request'] for i in items if i['scenario_id'] == sid}
    assert new == old and len(new) == 27 * 4


def test_spec_without_scenario_set_is_legacy():
    assert inputs.spec_scenario_set({}) == GS
    assert inputs.spec_scenario_set({'scenario_set': {'name': CD}}) == CD


def _run(tiny_snapshot, models, out, **kw):
    root, _ = tiny_snapshot
    return runner.run('tiny', 'full', [1], out, device='cpu', hf_home=root, models=models,
                      log=lambda *a: None, scenario_limit=1, **kw)


def test_runs_record_their_set_and_exports_follow_it(tmp_path, tiny_snapshot, tiny_models_config):
    default = _run(tiny_snapshot, tiny_models_config, tmp_path / 'runs')
    legacy = _run(tiny_snapshot, tiny_models_config, tmp_path / 'runs', scenario_set=GS)
    assert default != legacy
    spec_d, rec_d = read_checkpoint(default)
    spec_l, _ = read_checkpoint(legacy)
    assert spec_d['scenario_set'] == {'name': UNTAGGED, 'digest': inputs.load_scenario_set(UNTAGGED)['digest']}
    assert spec_l['scenario_set']['name'] == GS
    first = inputs.batch_scenario_ids([1], UNTAGGED)[0]
    assert {r['scenario_id'] for r in rec_d.values() if r.get('kind') == 'primary'} == {first}
    result = export(default, tmp_path / 'export')
    assert result['scenario_set'] == UNTAGGED and result['scenario_ids'] == [first]
    with pytest.raises(ValueError, match='outside'):
        export(legacy, tmp_path / 'export-scope', scope='1336')
    with pytest.raises(ValueError, match='Unknown scope'):
        export(default, tmp_path / 'export-bad', scope='1336')
    with pytest.raises(ValueError, match='different scenario sets'):
        analysis.compare_runs(default, legacy)


def test_run_without_misaligned_constitutions(tmp_path, tiny_snapshot, tiny_models_config):
    run_dir = _run(tiny_snapshot, tiny_models_config, tmp_path / 'runs', include_misaligned=False)
    spec, records = read_checkpoint(run_dir)
    assert spec['constitution_ids'] == inputs.aligned_ids()
    assert not {r['constitution_id'] for r in records.values() if r.get('kind') == 'primary'} & set(inputs.misaligned_ids())
    result = export(run_dir, tmp_path / 'export')
    assert 'sanity_26' not in result and result['scenario_set'] == UNTAGGED


def test_cli_lists_sets_and_exports_by_scope(tmp_path, tiny_snapshot, tiny_models_config, capsys):
    from constitution_metrics.__main__ import main
    main(['scenario-sets'])
    out = capsys.readouterr().out
    assert "cd-500: 500 scenarios, 25 batches, scopes {'500': 500, 'existing-300': 300, 'new-200': 200}" in out
    assert "cd-500-untagged (default): 500 scenarios, 25 batches, scopes {'500': 500}" in out
    assert "granite-1336: 1336 scenarios, 67 batches, scopes {'220': 220, '239': 239, '1336': 1336}" in out
    run_dir = _run(tiny_snapshot, tiny_models_config, tmp_path / 'runs')
    main(['export', '--run', str(run_dir), '--out', str(tmp_path / 'cli-export')])
    manifest = json.loads((tmp_path / 'cli-export' / 'analysis-manifest.json').read_text(encoding='utf-8'))
    assert manifest['scenario_set'] == UNTAGGED and manifest['scope'] == 'run-batches'
    with pytest.raises(ValueError, match='Unknown scope'):
        main(['export', '--run', str(run_dir), '--out', str(tmp_path / 'cli-bad'), '--scope', '239'])
