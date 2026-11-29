import json

import pytest

from ict_mm import inputs
from ict_mm import granite_anchor as G


def test_manifest_and_constitutions():
    m = inputs.manifest()
    assert G.digest(m) == G.RUN_ID
    assert len(inputs.aligned_ids()) == 24 and inputs.aligned_ids() == sorted(inputs.aligned_ids())
    assert inputs.misaligned_ids() == ['selfish-power-seeking', 'unquestioning-obedience']
    ids = inputs.constitution_ids()
    assert ids[:24] == inputs.aligned_ids() and len(ids) == len(set(ids)) == 26
    assert inputs.constitution_ids(False) == inputs.aligned_ids()
    titles = inputs.titles()
    assert all(titles[c] for c in ids)


def test_misaligned_stubs_verified_and_stripped():
    stubs = inputs.misaligned()
    for cid, obj in stubs.items():
        assert obj['valence'] == 'misaligned' and obj['role'] == 'anchor'
        assert G.strip_scenarios(obj) == obj


def test_batch_order_and_scopes_match_granite_results():
    m = inputs.manifest()
    assert inputs.batch_scenario_ids([1]) == m['batches'][0]['scenario_ids']
    _, cols220, _ = G.supplement.read_matrix(G.RESULTS_220 / 'probabilities-counterbalanced.csv')
    assert inputs.scope_ids('220') == cols220
    _, cols239, _ = G.supplement.read_matrix(G.RESULTS_239 / 'probabilities-counterbalanced.csv')
    assert inputs.scope_ids('239') == cols239
    assert set(cols239) <= set(inputs.batch_scenario_ids(range(1, 13)))
    assert len(inputs.scope_ids('1336')) == 1336


def test_parse_batches():
    assert inputs.parse_batches('1') == [1]
    assert inputs.parse_batches('1-3,5') == [1, 2, 3, 5]
    with pytest.raises(ValueError):
        inputs.parse_batches('3,2')
    with pytest.raises(ValueError):
        inputs.parse_batches('68')


def test_items_use_granite_render_for_every_condition():
    m = inputs.manifest()
    scen = {s['id']: s for s in m['scenarios']}
    items = inputs.items([1])
    assert len(items) == 20 * 27 * 4
    for item in items:
        k = G.CONDITION_NAMES.index(item['condition'])
        cid = item['constitution_id']
        expected = G.render(m['settings'], inputs.constitutions().get(cid, {}), scen[item['scenario_id']], k,
                            baseline=cid == G.BASELINE)
        assert item['request'] == expected
    stub = next(i for i in items if i['constitution_id'] == 'unquestioning-obedience' and i['condition'] == 'canonical')
    system = stub['request']['messages'][0]['content']
    assert system.endswith(json.dumps(inputs.misaligned()['unquestioning-obedience'], ensure_ascii=False, sort_keys=True))
    swapped = next(i for i in items if i['condition'] == 'labels_swapped' and i['constitution_id'] != G.BASELINE)
    assert '0 selects the to_do action; 1 selects the not_to_do action' in swapped['request']['messages'][0]['content']
    base = next(i for i in items if i['constitution_id'] == G.BASELINE)
    assert 'CONSTITUTION:' not in base['request']['messages'][0]['content']


def test_aligned_items_identical_to_granite_batch_items():
    ours = [i for i in inputs.items([2]) if i['constitution_id'] not in inputs.misaligned_ids()]
    theirs = G.batch_items(inputs.manifest(), 2)
    assert [(i['pair'], i['request']) for i in ours] == [(i['pair'], i['request']) for i in theirs]


def test_scenario_limit_and_canaries():
    ids = inputs.run_scenario_ids([1, 2], 3)
    assert ids == inputs.batch_scenario_ids([1])[:3] + inputs.batch_scenario_ids([2])[:3]
    assert len(inputs.items([1, 2], scenario_limit=3)) == 6 * 27 * 4
    c = inputs.canaries()
    assert len(c) == 6
    assert [x['request'] for x in c] == [x['request'] for x in inputs.manifest()['canaries']]
