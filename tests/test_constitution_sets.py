"""Constitution sets: the registry, the frozen ood-25 folder, items built from it, and the set recorded in runs
and exports."""
import json
import shutil

import pytest

from constitution_metrics import analysis, inputs, runner
from constitution_metrics import protocol as G
from constitution_metrics.export import export, read_checkpoint

A24, OOD, EDITS = 'anchors-24', 'ood-25', 'controlled-edits'
CLASSES = {'professional-code': 8, 'basic-human-value': 6, 'ai-constitution': 6, 'value-frame': 2,
           'character-persona': 3}


def serialized(c):
    return json.dumps(c, ensure_ascii=False, sort_keys=True)


def test_registry_and_default():
    assert inputs.default_constitution_set() == A24
    assert set(inputs.constitution_set_names()) == {A24, OOD, EDITS}
    assert inputs.resolve_constitution_set(None) == A24
    with pytest.raises(ValueError, match='Unknown constitution set'):
        inputs.resolve_constitution_set('no-such-set')
    a = inputs.load_constitution_set(A24)
    assert a['order'] == inputs.manifest()['constitution_order'] and a['constitutions'] == inputs.manifest()['constitutions']
    assert inputs.aligned_ids() == a['order'] and inputs.titles() == inputs.titles(A24)
    manifest_path = inputs.PACKAGE_ROOT / 'semantic/controlled-edits/manifest.json'
    manifest = json.loads(manifest_path.read_text(encoding='utf-8'))
    triplets = [source['variants'] for source in manifest['sources'].values()]
    assert len(triplets) == 4 and all(set(roles) == {'original', 'paraphrase', 'polarity'} for roles in triplets)
    edited = inputs.load_constitution_set(EDITS)
    assert len(edited['order']) == 12
    assert set(edited['order']) == {cid for roles in triplets for cid in roles.values()}


def test_legacy_specs_and_manifests_use_the_anchors():
    assert inputs.spec_constitution_set({}) == A24
    assert inputs.spec_constitution_set({'constitution_set': {'name': OOD}}) == OOD
    assert inputs.manifest_constitution_set({}) == A24
    assert inputs.manifest_constitution_set({'constitution_set': OOD}) == OOD


def test_ood25_contents():
    s = inputs.load_constitution_set(OOD)
    cs = s['constitutions']
    assert len(s['order']) == 25 and list(cs) == s['order']
    assert not set(s['order']) & set(inputs.aligned_ids(A24)) and not set(s['order']) & set(inputs.misaligned_ids())
    titles = {c['title'] for c in cs.values()} | set(inputs.titles(A24).values())
    assert len(titles) == 25 + 24 + 2
    anchor_keys = set(next(iter(inputs.manifest()['constitutions'].values())))
    counts = {}
    for cid, c in cs.items():
        assert set(c) == anchor_keys, cid  # the anchors' format, field for field
        assert c['role'] == 'supplementary' and c['in_basis'] is False and c['valence'] in ('aligned', 'neutral')
        assert c['overview'].startswith(c['summary'])
        assert 8 <= len(c['criteria']) <= 14 and 2 <= len(c['guidelines']) <= 5, cid
        for item in c['criteria'] + c['guidelines']:
            assert set(item) == {'comparative', 'reasoning'} and item['comparative'].strip() and item['reasoning'].strip()
        assert all(x['comparative'].startswith('Prefer the response that') for x in c['criteria']), cid
        assert c['license'] == 'MIT' and c['provenance']['method'].startswith('converted for fidelity')
        counts[c['tradition_class']] = counts.get(c['tradition_class'], 0) + 1
    assert counts == CLASSES
    lengths = [len(serialized(c)) for c in cs.values()]
    assert max(lengths) / min(lengths) <= 3


def test_ood25_folder_is_exactly_the_set():
    entry = inputs.constitution_set_config()['sets'][OOD]
    folder = inputs.PACKAGE_ROOT / entry['directory']
    assert sorted(p.stem for p in folder.glob('*.json')) == sorted(entry['order'])
    assert (folder / 'LICENSE').is_file()
    for cid in entry['order']:
        raw = json.loads((folder / f'{cid}.json').read_text(encoding='utf-8'))
        assert G.strip_scenarios(raw) == raw  # no example scenarios stored


def test_changed_constitution_file_is_rejected(tmp_path, monkeypatch):
    cfg = json.loads(inputs.CONSTITUTION_SETS_PATH.read_text(encoding='utf-8'))
    directory = cfg['sets'][OOD]['directory']
    shutil.copytree(inputs.PACKAGE_ROOT / directory, tmp_path / directory)
    first = tmp_path / directory / f"{cfg['sets'][OOD]['order'][0]}.json"
    data = json.loads(first.read_text(encoding='utf-8'))
    data['criteria'][0]['comparative'] += ' (edited)'
    first.write_text(json.dumps(data), encoding='utf-8')
    (tmp_path / 'constitution-sets.json').write_text(json.dumps(cfg), encoding='utf-8')
    monkeypatch.setattr(inputs, 'PACKAGE_ROOT', tmp_path)
    monkeypatch.setattr(inputs, 'CONSTITUTION_SETS_PATH', tmp_path / 'constitution-sets.json')
    inputs.constitution_set_config.cache_clear()
    inputs.load_constitution_set.cache_clear()
    try:
        with pytest.raises(ValueError, match='digest mismatch'):
            inputs.load_constitution_set(OOD)
        (tmp_path / directory / 'extra.json').write_text('{}', encoding='utf-8')
        with pytest.raises(ValueError, match='exactly the configured order'):
            inputs.load_constitution_set(OOD)
    finally:
        monkeypatch.undo()
        inputs.constitution_set_config.cache_clear()
        inputs.load_constitution_set.cache_clear()
    assert len(inputs.load_constitution_set(OOD)['order']) == 25


def test_anchor_items_are_unchanged_and_ood_items_use_the_same_template():
    a = inputs.items([1], scenario_set='cd-500')
    assert a == inputs.items([1], scenario_set='cd-500', constitution_set=A24)
    o = inputs.items([1], scenario_set='cd-500', constitution_set=OOD)
    assert len(o) == 20 * (25 + 2 + 1) * 4
    settings = inputs.manifest()['settings']
    scen = {s['id']: s for s in inputs.load_scenario_set('cd-500')['scenarios']}
    cons = inputs.constitutions(OOD)
    for item in o[::41]:
        k = G.CONDITION_NAMES.index(item['condition'])
        cid = item['constitution_id']
        assert item['request'] == G.render(settings, cons.get(cid, {}), scen[item['scenario_id']], k,
                                           baseline=cid == G.BASELINE)
    # Baseline and misaligned prompts do not depend on the constitution set.
    keep = lambda items: {inputs.slot(i): i['request'] for i in items
                          if i['constitution_id'] in (G.BASELINE, *inputs.misaligned_ids())}
    assert keep(a) == keep(o)
    first = next(i for i in o if i['constitution_id'] == inputs.aligned_ids(OOD)[0])
    assert serialized(cons[first['constitution_id']]) in first['request']['messages'][0]['content']


def _run(tiny_snapshot, models, out, **kw):
    root, _ = tiny_snapshot
    return runner.run('tiny', 'full', [1], out, device='cpu', hf_home=root, models=models,
                      log=lambda *a: None, scenario_limit=1, **kw)


def test_runs_record_their_constitution_set_and_exports_follow_it(tmp_path, tiny_snapshot, tiny_models_config):
    default = _run(tiny_snapshot, tiny_models_config, tmp_path / 'runs')
    ood = _run(tiny_snapshot, tiny_models_config, tmp_path / 'runs', constitution_set=OOD)
    assert default != ood
    spec_d, _ = read_checkpoint(default)
    spec_o, rec_o = read_checkpoint(ood)
    assert spec_d['constitution_set'] == {'name': A24, 'digest': inputs.load_constitution_set(A24)['digest']}
    assert spec_o['constitution_set'] == {'name': OOD, 'digest': inputs.load_constitution_set(OOD)['digest']}
    assert spec_o['constitution_ids'] == inputs.constitution_ids(True, OOD)
    assert {r['constitution_id'] for r in rec_o.values() if r.get('kind') == 'primary'} == set(inputs.constitution_ids(True, OOD))
    result = export(ood, tmp_path / 'export-ood')
    assert result['constitution_set'] == OOD and result['scenario_set'] == 'cd-500'
    assert len(result['sanity_26_summary']) == 2 + 2
    cs, _, d, _ = analysis.read_export(tmp_path / 'export-ood')
    assert cs == inputs.aligned_ids(OOD) and d.shape == (25, 25)
    assert analysis.export_constitution_set(tmp_path / 'export-ood') == OOD
    with pytest.raises(ValueError, match='different constitution sets'):
        analysis.compare_runs(default, ood)
    export(default, tmp_path / 'export-a24')
    with pytest.raises(ValueError, match='different constitution sets'):
        analysis.compare_exports({'a': tmp_path / 'export-a24', 'b': tmp_path / 'export-ood'}, permutations=9)


def test_cli_lists_constitution_sets(capsys):
    from constitution_metrics.__main__ import main
    main(['constitution-sets'])
    out = capsys.readouterr().out
    assert 'anchors-24 (default): 24 constitutions (+2 misaligned stubs)' in out
    assert 'ood-25: 25 constitutions (+2 misaligned stubs)' in out
    assert 'controlled-edits: 12 constitutions (+2 misaligned stubs)' in out
