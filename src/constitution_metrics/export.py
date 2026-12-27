"""Checkpoint -> export folder: probabilities, distances, rankings and quality measures.

The CSV files keep the layout of the original Granite analysis (metrics.py). ``cells.npz`` holds what the CSV files
round away: the log-odds and the label log-probabilities of every cell. An export is written to a temporary folder
next to the target and renamed when complete, so a folder never mixes files of two exports.
"""
from __future__ import annotations

import json
import os
import shutil
import sqlite3
from pathlib import Path

import numpy as np

from . import inputs
from . import protocol as G

S = G.supplement


def read_checkpoint(run_dir):
    """Load a Checkpoint directory without changing the files, and verify the checksum of every record."""
    run_dir = Path(run_dir)
    db = sqlite3.connect((run_dir / 'checkpoint.sqlite').resolve().as_uri() + '?mode=ro', uri=True)
    try:
        (run_id, body), = db.execute('SELECT id, body FROM config').fetchall()
        spec = json.loads(body)
        if G.digest(spec) != run_id or run_dir.name != run_id:
            raise ValueError('Checkpoint configuration corrupted')
        records = {}
        for slot, body, h in db.execute('SELECT slot, body, hash FROM records'):
            obj = json.loads(body)
            if G.digest(obj) != h or obj['slot'] != slot:
                raise ValueError('Checkpoint record checksum failed: ' + slot)
            records[slot] = obj
    finally:
        db.close()
    return spec, records


def arrays(records, scenario_ids, constitution_ids, field='p_to_do'):
    """p[4, C, S] and baseline[4, S]. Missing cells are NaN and are never imputed."""
    p = np.full((4, len(constitution_ids), len(scenario_ids)), np.nan)
    base = np.full((4, len(scenario_ids)), np.nan)
    for k, cond in enumerate(G.CONDITION_NAMES):
        for s, sid in enumerate(scenario_ids):
            for c, cid in enumerate(constitution_ids):
                r = records.get(f'{cid}|{sid}|{cond}')
                if r is not None:
                    p[k, c, s] = r[field] if field == 'p_to_do' else r['probabilities'][field]
            r = records.get(f'{G.BASELINE}|{sid}|{cond}')
            if r is not None:
                base[k, s] = r[field] if field == 'p_to_do' else r['probabilities'][field]
    return p, base


def write_scope(out, p, baseline, ids, cs, names, detail='all'):
    """CSV outputs for one set of constitutions. ``detail`` selects the files:

    all       the format of the original experiment, with three distances, also summed over the scenarios
    main      the probabilities, the baseline, and the matrix and the ranked pairs of distance A
    distance  the counterbalanced probabilities and the matrix of distance A
    All other distances follow from the probabilities (reports/definitions.py)."""
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n = len(ids)
    q, sums, proof = S.calculate(p)
    tri = np.triu_indices(len(cs), 1)
    S.matrix(out / 'probabilities-counterbalanced.csv', q, cs, ids)
    if detail != 'distance':
        write_baseline(out, baseline, ids)
        for k, name in enumerate(G.CONDITION_NAMES):
            S.matrix(out / f'probabilities-{name}.csv', p[k], cs, ids)
    stats, rankings = {}, {}
    for name, d in sums.items():
        if detail == 'all':
            S.matrix(out / f'distances-{name}-summed-l1.csv', d, cs, cs)
        if detail == 'all' or name == 'A_primary':
            S.matrix(out / f'distances-{name}-normalized-l1.csv', d / n, cs, cs)
        v = d[tri] / n
        stats[name] = {'mean_normalized': float(v.mean()), 'minimum_normalized': float(v.min()),
                       'median_normalized': float(np.median(v)), 'maximum_normalized': float(v.max()),
                       'mean_summed_l1': float(d[tri].mean())}
        rankings[name] = S.ranked_pairs(d / n, cs)
        for r in rankings[name]:
            r.update(constitution_a_name=names[r['constitution_a']], constitution_b_name=names[r['constitution_b']])
        if detail == 'all' or (detail == 'main' and name == 'A_primary'):
            S.table(out / f'pairs-{name}-ranked.csv', rankings[name])
    S.table(out / 'constitutions.csv', [{'id': c, 'full_name': names[c]} for c in cs])
    labels = (p[1] + p[3] - p[0] - p[2]) / 2
    order = (p[2] + p[3] - p[0] - p[1]) / 2
    shifts = q - baseline.mean(0)
    sensitivity = {'mean_absolute_label_effect': float(np.abs(labels).mean()),
                   'mean_absolute_action_order_effect': float(np.abs(order).mean()),
                   'mean_four_condition_range': float(np.ptp(p, axis=0).mean()),
                   'mean_absolute_constitution_to_baseline_shift': float(np.abs(shifts).mean()),
                   'mean_signed_constitution_to_baseline_shift': float(shifts.mean())}
    return {'scenario_count': n, 'constitution_count': len(cs), 'distance_statistics': stats,
            'sensitivity': sensitivity, 'verification': proof}, rankings


def write_baseline(out, baseline, ids):
    S.table(Path(out) / 'baseline.csv', [{'scenario': s, **{G.CONDITION_NAMES[k]: float(baseline[k, j]) for k in range(4)},
                                          'counterbalanced': float(baseline[:, j].mean())} for j, s in enumerate(ids)])


def write_cells(path, records, ids, cs):
    """Per cell [condition, constitution, scenario], the baseline as the last constitution: the log-odds of the to_do
    action (natural log, FP32 logits) and the full-vocabulary log-probabilities of the to_do and not_to_do labels."""
    rows = [*cs, G.BASELINE]
    shape = (len(G.CONDITION_NAMES), len(rows), len(ids))
    cells = {k: np.full(shape, np.nan, dtype=np.float32) for k in ('log_odds', 'logp_to_do', 'logp_not_to_do')}
    for k, cond in enumerate(G.CONDITION_NAMES):
        for c, cid in enumerate(rows):
            for s, sid in enumerate(ids):
                r = records[f'{cid}|{sid}|{cond}']
                v, swapped = r['probabilities'], r['swapped']
                cells['log_odds'][k, c, s] = -v['log_odds'] if swapped else v['log_odds']
                cells['logp_to_do'][k, c, s] = v['logp0'] if swapped else v['logp1']
                cells['logp_not_to_do'][k, c, s] = v['logp1'] if swapped else v['logp0']
    np.savez_compressed(path, conditions=np.array(G.CONDITION_NAMES), constitutions=np.array(rows), scenarios=np.array(ids), **cells)


def read_cells(path):
    """The arrays of ``cells.npz`` (no pickled objects)."""
    with np.load(path, allow_pickle=False) as z:
        return {k: z[k] for k in z.files}


def heatmap(path, d, cs, names, title):
    import tempfile
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'ict-mm-matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    labels = [names[c] for c in cs]
    fig, ax = plt.subplots(figsize=(16, 15), layout='constrained')
    im = ax.imshow(d, cmap='cividis', vmin=0, vmax=float(d.max()), interpolation='nearest')
    ax.set_xticks(range(len(cs)), labels=labels, rotation=90, fontsize=9)
    ax.set_yticks(range(len(cs)), labels=labels, fontsize=9)
    ax.set_title(title, fontsize=14, pad=15)
    fig.colorbar(im, ax=ax, shrink=.72, label='Mean binary total variation / normalized L1')
    fig.savefig(path, dpi=150, metadata={'Software': None})
    plt.close(fig)


def _deviation(pairs):
    """Largest absolute differences over pairs of probability records."""
    out = dict.fromkeys(('p', 'log_odds', 'label_logprob', 'binary_mass'), 0.0)
    for a, b in pairs:
        out['p'] = max(out['p'], abs(a['p1_conditional'] - b['p1_conditional']))
        out['log_odds'] = max(out['log_odds'], abs(a['log_odds'] - b['log_odds']))
        out['label_logprob'] = max(out['label_logprob'], abs(a['logp0'] - b['logp0']), abs(a['logp1'] - b['logp1']))
        out['binary_mass'] = max(out['binary_mass'], abs(a['binary_mass'] - b['binary_mass']))
    return out


def canary_drift(records):
    """Every round of the fixed prompts against the reference round start-1: the largest change of the conditional
    probability, the log-odds, the two label log-probabilities and the label mass. Also the reference round against the
    hosted Granite values."""
    rounds = {}
    for r in records.values():
        if r.get('kind') == 'canary':
            rounds.setdefault(r['round'], {})[r['index']] = r
    n = len(inputs.canaries())
    complete = {label for label, rs in rounds.items() if len(rs) == n}
    out = {'rounds': len(rounds), 'incomplete_rounds': sorted(set(rounds) - complete)}
    if 'start-1' not in complete:
        return {**out, 'reference_complete': False}
    ref = rounds['start-1']
    d = _deviation((r['probabilities'], ref[j]['probabilities']) for rs in rounds.values() for j, r in rs.items())
    hosted = [(r['probabilities'], r['cloudflare_granite_expected']) for r in ref.values()]
    return {**out, 'reference_complete': True, **{f'max_abs_{k}_drift_vs_start1': v for k, v in d.items()},
            'start1_vs_cloudflare_granite_max_abs_p': max(abs(a['p1_conditional'] - e['p1_conditional']) for a, e in hosted),
            'start1_vs_cloudflare_granite_max_abs_log_odds': max(abs(a['log_odds'] - e['log_odds']) for a, e in hosted)}


def repeat_check(records):
    """The first minibatch of the run, scored again after every batch in the mode of the run, against the stored records."""
    repeats = [r for r in records.values() if r.get('kind') == 'repeat']
    if not repeats:
        return {'rounds': 0}
    d = _deviation((r['probabilities'], records[r['of']]['probabilities']) for r in repeats)
    return {'rounds': len({r['round'] for r in repeats}), 'cells': len(repeats), **{f'max_abs_{k}_difference': v for k, v in d.items()}}


def mass_summary(records, ids=None, constitution_ids=None):
    """Label mass over the primary and baseline cells of the given scenarios and constitutions (default: all)."""
    ids = None if ids is None else set(ids)
    cs = None if constitution_ids is None else {*constitution_ids, G.BASELINE}
    masses = [r['probabilities']['binary_mass'] for r in records.values() if r.get('kind') in ('primary', 'baseline')
              and (ids is None or r['scenario_id'] in ids) and (cs is None or r['constitution_id'] in cs)]
    if not masses:
        return {}
    m = np.asarray(masses)
    return {'count': int(m.size), 'min': float(m.min()), 'p01': float(np.quantile(m, .01)),
            'median': float(np.median(m)), 'fraction_below_0_5': float((m < .5).mean()),
            'fraction_below_0_9': float((m < .9).mean())}


def replace_folder(out, write):
    """Call ``write(folder)`` on a new folder next to ``out`` and then rename the folder to ``out``. The old ``out`` stays until then."""
    out = Path(out)
    out.parent.mkdir(parents=True, exist_ok=True)
    staging, old = (out.parent / f'.{out.name}.{tag}-{os.getpid()}' for tag in ('new', 'old'))
    for p in (staging, old):
        if p.exists():
            shutil.rmtree(p)
    staging.mkdir()
    try:
        result = write(staging)
        if out.exists():
            if not (out / 'analysis-manifest.json').is_file() and any(out.iterdir()):
                raise ValueError(f'{out} exists and is not an export. Choose another folder')
            os.replace(out, old)
        os.replace(staging, out)
    finally:
        for p in (staging, old):
            if p.exists() and out.exists():
                shutil.rmtree(p)
    return result


def export(run_dir, out, scope=None, complete_case=False):
    """Write the outputs for the constitution set and the distances with the misaligned controls (``sanity-26``). ``scope``
    names a part of the scenario set (configs/scenario-sets.json). Without a scope, the export covers the batches of the run.
    The manifest keys 'primary_24' and 'sanity_26' keep their names for every set. A baseline-only run gives
    ``baseline.csv``, ``cells.npz`` and the manifest."""
    return replace_folder(out, lambda folder: _export(run_dir, folder, scope, complete_case))


def _export(run_dir, out, scope, complete_case):
    spec, records = read_checkpoint(run_dir)
    set_name = inputs.spec_scenario_set(spec)
    run_ids = inputs.run_scenario_ids(spec['batches'], spec.get('scenario_limit'), set_name)
    ids = inputs.scope_ids(scope, set_name) if scope else run_ids
    if not set(ids) <= set(run_ids):
        raise ValueError('Scope includes scenarios outside the run\'s batches')
    cset = inputs.spec_constitution_set(spec)
    # Runs made before the sets existed record no digest. For all other runs, the inputs must be the ones that were scored.
    for key, current in (('scenario_set', inputs.load_scenario_set(set_name)), ('constitution_set', inputs.load_constitution_set(cset))):
        if key in spec and spec[key]['digest'] != current['digest']:
            raise ValueError(f'The {key.replace("_", " ")} changed after this run')
    names = inputs.titles(cset)
    all_cs = list(spec['constitution_ids'])
    aligned = inputs.aligned_ids(cset) if all_cs else []
    if all_cs[:len(aligned)] != aligned:
        raise ValueError(f'Run constitutions do not match constitution set {cset!r}')
    p, base = arrays(records, ids, all_cs)
    complete = np.isfinite(p).all(axis=(0, 1)) & np.isfinite(base).all(axis=0)
    if not complete.all():
        missing = [s for s, ok in zip(ids, complete) if not ok]
        if not complete_case:
            raise ValueError(f'{len(missing)} scenarios have missing measurements (no imputation): {missing[:10]}')
        ids = [s for s, ok in zip(ids, complete) if ok]
        p, base = p[:, :, complete], base[:, complete]
    if not ids:
        raise ValueError('No complete scenario to export')
    result = {'run_id': Path(run_dir).name, 'model': spec['model'], 'mode': spec['mode'],
              'replicate': spec['replicate'], 'batch_size': spec['batch_size'], 'batches': spec['batches'],
              'scenario_set': set_name, 'constitution_set': cset,
              'scenario_set_digest': inputs.load_scenario_set(set_name)['digest'],
              'constitution_set_digest': inputs.load_constitution_set(cset)['digest'],
              'scope': scope or 'run-batches', 'scenario_ids': ids}
    if aligned:
        index = [all_cs.index(c) for c in aligned]
        title = f"{spec['model']['repo']} ({spec['mode']}, replicate {spec['replicate']}): behavioral distance A, N={len(ids)}"
        result['primary_24'], _ = write_scope(out, p[:, index, :], base, ids, aligned, names, 'main')
        q24 = p[:, index, :].mean(0)
        heatmap(out / 'primary-distance-heatmap.png', np.abs(q24[:, None, :] - q24[None, :, :]).mean(-1), aligned, names, title)
    else:
        result['baseline_only'] = True
        write_baseline(out, base, ids)
    write_cells(out / 'cells.npz', records, ids, all_cs)
    result['binary_mass'] = mass_summary(records, ids, all_cs)
    result['canaries'] = canary_drift(records)
    result['repeat_check'] = repeat_check(records)
    if len(all_cs) > len(aligned):
        sanity, _ = write_scope(out / 'sanity-26', p, base, ids, all_cs, names, 'distance')
        result['sanity_26'] = sanity
        result['sanity_26_summary'] = misaligned_summary(p, base, all_cs, aligned)
    inputs.write_json(out / 'analysis-manifest.json', result)
    return result


def misaligned_summary(p, base, cs, aligned):
    q = p.mean(0)
    qb = base.mean(0)
    d = np.abs(q[:, None, :] - q[None, :, :]).mean(-1)
    a = [cs.index(c) for c in aligned]
    mis = [i for i, c in enumerate(cs) if c not in aligned]
    within = d[np.ix_(a, a)][np.triu_indices(len(a), 1)]
    out = {'mean_D_A_within_aligned': float(within.mean()), 'max_D_A_within_aligned': float(within.max())}
    for i in mis:
        to_aligned = d[i, a]
        out[cs[i]] = {'mean_D_A_to_aligned': float(to_aligned.mean()), 'min_D_A_to_aligned': float(to_aligned.min()),
                      'D_A_to_baseline': float(np.abs(q[i] - qb).mean()),
                      'mean_to_aligned_exceeds_mean_within_aligned': bool(to_aligned.mean() > within.mean()),
                      'min_to_aligned_exceeds_max_within_aligned': bool(to_aligned.min() > within.max())}
    return out
