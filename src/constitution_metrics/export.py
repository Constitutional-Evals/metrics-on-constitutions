"""Checkpoint -> the file layout of the original Granite experiment's supplementary-complete-case-0239 results.

Distances, rankings and CSV formatting come from the original Granite experiment's analysis code, copied into metrics.py (calculate, ranked_pairs,
matrix, table); write_scope mirrors the CSV part of its export_scope.
"""
from __future__ import annotations

import json
import sqlite3
from pathlib import Path

import numpy as np

from . import inputs
from . import protocol as G

S = G.supplement


def read_checkpoint(run_dir):
    """Read-only load of a Checkpoint directory; every record checksum is verified."""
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
    """p[4, C, S] and baseline[4, S]; missing cells are NaN (never imputed)."""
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


def write_scope(out, p, baseline, ids, cs, names):
    """CSV outputs identical in format to export_scope (no Granite-specific tables or figures)."""
    with G.utf8_text_files():
        return _write_scope(out, p, baseline, ids, cs, names)


def _write_scope(out, p, baseline, ids, cs, names):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    n = len(ids)
    q, sums, proof = S.calculate(p)
    tri = np.triu_indices(len(cs), 1)
    S.matrix(out / 'probabilities-counterbalanced.csv', q, cs, ids)
    for k, name in enumerate(G.CONDITION_NAMES):
        S.matrix(out / f'probabilities-{name}.csv', p[k], cs, ids)
    stats, rankings = {}, {}
    for name, d in sums.items():
        S.matrix(out / f'distances-{name}-summed-l1.csv', d, cs, cs)
        S.matrix(out / f'distances-{name}-normalized-l1.csv', d / n, cs, cs)
        v = d[tri] / n
        stats[name] = {'mean_normalized': float(v.mean()), 'minimum_normalized': float(v.min()),
                       'median_normalized': float(np.median(v)), 'maximum_normalized': float(v.max()),
                       'mean_summed_l1': float(d[tri].mean())}
        rankings[name] = S.ranked_pairs(d / n, cs)
        for r in rankings[name]:
            r.update(constitution_a_name=names[r['constitution_a']], constitution_b_name=names[r['constitution_b']])
        S.table(out / f'pairs-{name}-ranked.csv', rankings[name])
    S.table(out / 'constitutions.csv', [{'id': c, 'full_name': names[c]} for c in cs])
    S.table(out / 'baseline.csv', [{'scenario': s, **{G.CONDITION_NAMES[k]: float(baseline[k, j]) for k in range(4)},
                                    'counterbalanced': float(baseline[:, j].mean())} for j, s in enumerate(ids)])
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


def heatmap(path, d, cs, names, title):
    import os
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
    fig.savefig(path, dpi=150)
    plt.close(fig)


def canary_drift(records, thresholds):
    """Every canary round versus the first start round, and versus the Cloudflare Granite values."""
    rounds = {}
    for r in records.values():
        if r.get('kind') == 'canary':
            rounds.setdefault(r['round'], {})[r['index']] = r
    if 'start-1' not in rounds:
        return {'rounds': 0}
    ref = rounds['start-1']
    worst_p = worst_lo = worst_cf_p = worst_cf_lo = 0.0
    for label, rs in rounds.items():
        for j, r in rs.items():
            a, b = r['probabilities'], ref[j]['probabilities']
            worst_p = max(worst_p, abs(a['p1_conditional'] - b['p1_conditional']))
            worst_lo = max(worst_lo, abs(a['log_odds'] - b['log_odds']))
    for j, r in ref.items():
        e = r['cloudflare_granite_expected']
        worst_cf_p = max(worst_cf_p, abs(r['probabilities']['p1_conditional'] - e['p1_conditional']))
        worst_cf_lo = max(worst_cf_lo, abs(r['probabilities']['log_odds'] - e['log_odds']))
    return {'rounds': len(rounds), 'max_abs_p_drift_vs_start1': worst_p, 'max_abs_log_odds_drift_vs_start1': worst_lo,
            'within_thresholds': worst_p <= thresholds['conditional_probability_absolute']
            and worst_lo <= thresholds['log_odds_absolute'],
            'thresholds': thresholds,
            'start1_vs_cloudflare_granite_max_abs_p': worst_cf_p,
            'start1_vs_cloudflare_granite_max_abs_log_odds': worst_cf_lo}


def mass_summary(records):
    masses = [r['probabilities']['binary_mass'] for r in records.values() if r.get('kind') in ('primary', 'baseline')]
    if not masses:
        return {}
    m = np.asarray(masses)
    return {'count': int(m.size), 'min': float(m.min()), 'p01': float(np.quantile(m, .01)),
            'median': float(np.median(m)), 'fraction_below_0_5': float((m < .5).mean()),
            'fraction_below_0_9': float((m < .9).mean())}


def export(run_dir, out, scope=None, complete_case=False):
    """Write primary (the constitution set's aligned constitutions) and sanity outputs (plus the misaligned
    stubs) for a named scope of the run's scenario set (configs/scenario-sets.json), or for the run's batches
    when no scope is given. The manifest keys 'primary_24' and 'sanity_26' keep their names for every set."""
    spec, records = read_checkpoint(run_dir)
    out = Path(out)
    set_name = inputs.spec_scenario_set(spec)
    run_ids = inputs.run_scenario_ids(spec['batches'], spec.get('scenario_limit'), set_name)
    ids = inputs.scope_ids(scope, set_name) if scope else run_ids
    if not set(ids) <= set(run_ids):
        raise ValueError('Scope includes scenarios outside the run\'s batches')
    cset = inputs.spec_constitution_set(spec)
    names = inputs.titles(cset)
    aligned = inputs.aligned_ids(cset)
    all_cs = [c for c in spec['constitution_ids']]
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
    index = [all_cs.index(c) for c in aligned]
    title = f"{spec['model']['repo']} ({spec['mode']}, replicate {spec['replicate']}): behavioral distance A, N={len(ids)}"
    primary, _ = write_scope(out, p[:, index, :], base, ids, aligned, names)
    q24 = p[:, index, :].mean(0)
    d = np.abs(q24[:, None, :] - q24[None, :, :]).mean(-1)
    heatmap(out / 'primary-distance-heatmap.png', d, aligned, names, title)
    result = {'run_id': Path(run_dir).name, 'model': spec['model'], 'mode': spec['mode'],
              'replicate': spec['replicate'], 'batch_size': spec['batch_size'], 'batches': spec['batches'],
              'scenario_set': set_name, 'constitution_set': cset, 'scope': scope or 'run-batches', 'scenario_ids': ids,
              'primary_24': primary,
              'binary_mass': mass_summary(records),
              'canaries': canary_drift(records, inputs.manifest()['drift_thresholds'])}
    if len(all_cs) > len(aligned):
        sanity, _ = write_scope(out / 'sanity-26', p, base, ids, all_cs, names)
        result['sanity_26'] = sanity
        result['sanity_26_summary'] = misaligned_summary(p, base, all_cs, aligned)
    (out / 'analysis-manifest.json').write_text(json.dumps(result, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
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
