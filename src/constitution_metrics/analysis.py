"""Comparison of two runs, comparison of local and hosted Granite results, loading of exports with checks, and comparisons
of models with one another and with text-based rankings."""
from __future__ import annotations

import csv
import json
import math
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

from . import inputs
from . import protocol as G
from .export import arrays, read_checkpoint

S = G.supplement
SPLITS = 1000  # random splits of the scenarios into halves
SEED = 20261021


def upper(d):
    return np.asarray(d)[np.triu_indices(len(d), 1)]


def distance_A(q):
    return np.abs(q[:, None, :] - q[None, :, :]).mean(-1)


def spearman(a, b):
    """Spearman rank correlation with average ranks for ties."""
    r = float(spearmanr(a, b).statistic)
    if not math.isfinite(r):
        raise ValueError('The correlation is undefined, because all values of a ranking are equal')
    return r


def nearest_neighbors(d, ids):
    return [min((j for j in range(len(ids)) if j != i), key=lambda j: (d[i, j], ids[j])) for i in range(len(ids))]


def nn_agreement(d1, d2, ids):
    a, b = nearest_neighbors(d1, ids), nearest_neighbors(d2, ids)
    return sum(x == y for x, y in zip(a, b))


def tied(values):
    """Values rounded to 10 decimals. Ratings are averages of decimal scores, so equal ratings can differ in the last
    floating-point bits (0.3 and 0.30000000000000004). Rounding restores the ties before ranking."""
    return np.round(np.asarray(values, dtype=float), 10)


def rank_matrix(d):
    """Symmetric matrix of the average ranks of the pairwise distances."""
    n = len(d)
    out = np.zeros((n, n))
    out[np.triu_indices(n, 1)] = rankdata(upper(d))
    return out + out.T


def mantel(d1, d2, permutations=9999, seed=SEED, block=500):
    """Mantel test with the Spearman correlation: the constitution labels of d2 are permuted. One-sided p-value for a positive correlation."""
    d1, d2 = np.asarray(d1), np.asarray(d2)
    observed = spearman(upper(d1), upper(d2))
    rng = np.random.default_rng(seed)
    a = rankdata(upper(d1))
    a = (a - a.mean()) / np.linalg.norm(a - a.mean())
    # A relabeling only rearranges the ranks of d2, so they are computed once.
    r2 = rank_matrix(d2)
    i, j = np.triu_indices(len(d2), 1)
    b = r2[i, j]
    mean, norm = b.mean(), np.linalg.norm(b - b.mean())
    count = 0
    for start in range(0, permutations, block):
        perms = np.array([rng.permutation(len(d2)) for _ in range(min(block, permutations - start))])
        count += int(((r2[perms[:, i], perms[:, j]] - mean) @ a / norm >= observed - 1e-12).sum())
    return observed, (count + 1) / (permutations + 1)


def pair_differences(q):
    """|q_i - q_j| for every constitution pair (rows, in the order of ``upper``) and scenario (columns)."""
    i, j = np.triu_indices(len(q), 1)
    return np.abs(q[i] - q[j])


def column_ranks(d):
    return rankdata(d, axis=0)


def column_correlations(a, b):
    """Pearson correlation of every column of a with the same column of b."""
    a, b = a - a.mean(0), b - b.mean(0)
    return (a * b).sum(0) / np.sqrt((a ** 2).sum(0) * (b ** 2).sum(0))


def split_half(q, splits=SPLITS, seed=SEED):
    """Split-half correlation of the distance ranking: mean Spearman correlation between the distances computed on two
    disjoint random halves of the scenarios, over ``splits`` splits. None with fewer than four scenarios."""
    n = q.shape[1]
    half = n // 2
    if half < 2:
        return None
    x = pair_differences(q)
    rng = np.random.default_rng(seed)
    first, second = np.zeros((n, splits)), np.zeros((n, splits))
    for k in range(splits):
        p = rng.permutation(n)
        first[p[:half], k] = second[p[half:2 * half], k] = 1
    r = column_correlations(column_ranks(tied(x @ first / half)), column_ranks(tied(x @ second / half)))
    if not np.isfinite(r).all():
        raise ValueError('The correlation is undefined, because all values of a ranking are equal')
    return float(r.mean())


def offset_removed_q(q, eps=1e-6):
    """Subtract the mean log-odds of every constitution (tendency to choose to_do) and keep the global mean."""
    z = np.log(np.clip(q, eps, 1 - eps)) - np.log(np.clip(1 - q, eps, 1 - eps))
    z = z - z.mean(axis=1, keepdims=True) + z.mean()
    return 1 / (1 + np.exp(-z))


def _quantiles(values):
    v = np.abs(np.asarray(values, dtype=float)).ravel()
    return {'mean': float(v.mean()), 'median': float(np.median(v)), 'p95': float(np.quantile(v, .95)),
            'p99': float(np.quantile(v, .99)), 'max': float(v.max())}


def compare_runs(reference_dir, other_dir):
    """Differences between two runs of one model on the scenario batches that both cover (e.g. full and cached mode, two
    batch sizes, two precisions, or two replicates): individual probabilities, label mass, and the distances between
    constitutions."""
    if Path(reference_dir).resolve() == Path(other_dir).resolve():
        raise ValueError('Give two different runs, not one run twice')
    spec_a, rec_a = read_checkpoint(reference_dir)
    spec_b, rec_b = read_checkpoint(other_dir)
    if G.digest(spec_a) == G.digest(spec_b):
        raise ValueError('Both folders hold the same run')
    same = lambda spec: {k: v for k, v in spec['model'].items() if k not in ('modes', 'batch_size', 'dtype', 'head_dtype')}
    if same(spec_a) != same(spec_b):
        raise ValueError('Runs are for different models')
    set_name = inputs.spec_scenario_set(spec_a)
    if inputs.spec_scenario_set(spec_b) != set_name:
        raise ValueError('Runs use different scenario sets')
    cset = inputs.spec_constitution_set(spec_a)
    if inputs.spec_constitution_set(spec_b) != cset:
        raise ValueError('Runs use different constitution sets')
    for key in ('scenario_set', 'constitution_set'):
        if key in spec_a and key in spec_b and spec_a[key] != spec_b[key]:
            raise ValueError(f'The {key.replace("_", " ")} changed between the runs')
    if spec_a['constitution_ids'] != spec_b['constitution_ids']:
        raise ValueError('Runs score different constitutions')
    if spec_a.get('scenario_limit') != spec_b.get('scenario_limit'):
        raise ValueError('Runs use different scenario limits')
    common = [b for b in spec_a['batches'] if b in spec_b['batches']]
    if not common:
        raise ValueError('The runs have no batch in common')
    ids = inputs.run_scenario_ids(common, spec_a.get('scenario_limit'), set_name)
    rows = [*spec_a['constitution_ids'], G.BASELINE]
    slots = [f'{c}|{s}|{k}' for c in rows for s in ids for k in G.CONDITION_NAMES]
    missing = [s for s in slots if s not in rec_a or s not in rec_b]
    if missing:
        raise ValueError(f'Incomplete runs: {len(missing)} cells are missing, e.g. {missing[:3]}')
    changed = [s for s in slots if rec_a[s]['prompt_digest'] != rec_b[s]['prompt_digest']]
    if changed:
        raise ValueError(f'The runs scored different prompts, e.g. {changed[0]}')
    diff = lambda f: np.array([f(rec_a[s]) - f(rec_b[s]) for s in slots])
    describe = lambda name, spec: {'run_id': Path(name).name, 'mode': spec['mode'], 'batch_size': spec['batch_size'],
                                   'replicate': spec['replicate'], 'dtype': spec['model'].get('dtype', 'bfloat16')}
    qa, qb = (np.array([[np.mean([r[f'{c}|{s}|{k}']['p_to_do'] for k in G.CONDITION_NAMES]) for s in ids] for c in rows])
              for r in (rec_a, rec_b))
    out = {'reference': describe(reference_dir, spec_a), 'other': describe(other_dir, spec_b), 'batches': common,
           'scenarios': len(ids), 'constitutions': len(rows) - 1, 'cells': len(slots),
           'identical_cells_fraction': float((diff(lambda r: r['p_to_do']) == 0).mean()),
           'abs_dp': _quantiles(diff(lambda r: r['p_to_do'])),
           'abs_dlog_odds': _quantiles(diff(lambda r: r['probabilities']['log_odds'])),
           'abs_dlabel_logprob': _quantiles([diff(lambda r: r['probabilities'][k]) for k in ('logp0', 'logp1')]),
           'abs_dbinary_mass': _quantiles(diff(lambda r: r['probabilities']['binary_mass'])),
           'abs_dq': _quantiles(qa - qb), 'q_crossing_0_5': int(((qa > .5) != (qb > .5)).sum()), 'q_cells': int(qa.size)}
    if spec_a['constitution_ids']:
        cs = inputs.aligned_ids(cset)
        da, db = distance_A(qa[:len(cs)]), distance_A(qb[:len(cs)])
        out['distance_A'] = {'mean_reference': float(upper(da).mean()), 'abs_difference': _quantiles(upper(da) - upper(db)),
                             'spearman': spearman(upper(da), upper(db)) if len(cs) > 2 else None,
                             'nearest_neighbor_agreement': nn_agreement(da, db, cs), 'pairs': len(upper(da))}
    return out


def read_matrix(path):
    return S.read_matrix(path)


def granite_vs_cloudflare(run_dir):
    """A local Granite run against the hosted (Cloudflare) results of the original experiment on 239 scenarios."""
    spec, records = read_checkpoint(run_dir)
    if spec['model']['repo'] != 'ibm-granite/granite-4.0-h-micro':
        raise ValueError('Not a Granite run')
    if inputs.spec_scenario_set(spec) != inputs.LEGACY_SCENARIO_SET:
        raise ValueError(f'The Cloudflare reference covers the {inputs.LEGACY_SCENARIO_SET} scenarios only')
    if inputs.spec_constitution_set(spec) != inputs.LEGACY_CONSTITUTION_SET:
        raise ValueError(f'The Cloudflare reference covers the {inputs.LEGACY_CONSTITUTION_SET} constitutions only')
    ids = inputs.scope_ids('239', inputs.LEGACY_SCENARIO_SET)
    cs = inputs.aligned_ids(inputs.LEGACY_CONSTITUTION_SET)
    p, base = arrays(records, ids, cs)
    if not (np.isfinite(p).all() and np.isfinite(base).all()):
        raise ValueError('Granite run does not cover the 239 scenarios completely')
    out = {'run_id': Path(run_dir).name, 'scenarios': len(ids), 'conditions': {}}
    for k, cond in enumerate(G.CONDITION_NAMES):
        rows, cols, ref = read_matrix(G.RESULTS_239 / f'probabilities-{cond}.csv')
        if rows != cs or cols != ids:
            raise ValueError(f'The hosted reference for {cond} does not cover the expected grid')
        diff = np.abs(p[k] - ref)
        out['conditions'][cond] = {'max_abs_dp': float(diff.max()), 'mean_abs_dp': float(diff.mean()),
                                   'pearson': float(np.corrcoef(p[k].ravel(), ref.ravel())[0, 1]),
                                   'spearman': spearman(p[k].ravel(), ref.ravel())}
    rows, cols, ref_q = read_matrix(G.RESULTS_239 / 'probabilities-counterbalanced.csv')
    q = p.mean(0)
    out['counterbalanced'] = {'max_abs_dq': float(np.abs(q - ref_q).max()), 'mean_abs_dq': float(np.abs(q - ref_q).mean()),
                              'pearson': float(np.corrcoef(q.ravel(), ref_q.ravel())[0, 1])}
    with (G.RESULTS_239 / 'baseline.csv').open(encoding='utf-8') as f:
        rows_b = list(csv.DictReader(f))
    if [r['scenario'] for r in rows_b] != ids:
        raise ValueError('The hosted baseline does not cover the expected scenarios')
    ref_base = np.array([[float(r[c]) for r in rows_b] for c in G.CONDITION_NAMES])
    out['baseline'] = {'max_abs_dp': float(np.abs(base - ref_base).max()), 'mean_abs_dp': float(np.abs(base - ref_base).mean())}
    _, _, ref_d = read_matrix(G.RESULTS_239 / 'distances-A_primary-normalized-l1.csv')
    d = distance_A(q)
    out['D_A'] = {'spearman': spearman(upper(d), upper(ref_d)), 'pearson': float(np.corrcoef(upper(d), upper(ref_d))[0, 1]),
                  'local_mean': float(upper(d).mean()), 'cloudflare_mean': float(upper(ref_d).mean()),
                  'nearest_neighbor_agreement': nn_agreement(d, ref_d, cs)}
    return out


def read_manifest(path):
    """The analysis manifest of an export directory ({} for the original Granite experiment's exports)."""
    path = Path(path) / 'analysis-manifest.json'
    return json.loads(path.read_text(encoding='utf-8')) if path.is_file() else {}


def export_constitution_set(path):
    """Constitution set of an export directory, as recorded in the analysis manifest. Older exports and the exports of the
    original experiment record no set and use anchors-24."""
    return inputs.manifest_constitution_set(read_manifest(path))


def read_export(path):
    """Distances A and counterbalanced q from an export directory (ours or the original Granite experiment's)."""
    path = Path(path)
    cs, cols, d = read_matrix(path / 'distances-A_primary-normalized-l1.csv')
    rows, ids, q = read_matrix(path / 'probabilities-counterbalanced.csv')
    if rows != cs or cols != cs:
        raise ValueError(f'Inconsistent export: {path}')
    return cs, ids, d, q


def read_conditions(path):
    """p[condition, constitution, scenario] of an export directory, checked against the counterbalanced q."""
    cs, ids, _, q = read_export(path)
    out = []
    for cond in G.CONDITION_NAMES:
        rows, cols, p = read_matrix(Path(path) / f'probabilities-{cond}.csv')
        if rows != cs or cols != ids:
            raise ValueError(f'Inconsistent export: {path} ({cond})')
        out.append(p)
    p = np.array(out)
    if not np.allclose(p.mean(0), q, rtol=0, atol=1e-12):
        raise ValueError(f'{path}: the counterbalanced probabilities are not the mean of the four conditions')
    return p


def _model_of(manifest):
    m = manifest.get('model') or {}
    return m.get('repo'), m.get('revision'), json.dumps(m.get('adapter'), sort_keys=True)


def load_exports(exports):
    """{label: directory} -> {label: (scenario ids, q, manifest)}, validated.

    Every export must match the recorded constitution set, and the distances must follow from the probabilities. A label
    that is a model key of configs/models.json must name an export of this model. The same folder, run or model may not
    appear twice, so a comparison between models never compares a model with itself.
    """
    from .runner import load_models
    known = {k: (e['repo'], e['revision'], 'null') for k, e in load_models().items()}
    out, identity, seen = {}, {}, {}
    for label, path in exports.items():
        path = Path(path)
        cs, ids, d, q = read_export(path)
        manifest = read_manifest(path)
        cset = inputs.manifest_constitution_set(manifest)
        if cs != inputs.aligned_ids(cset):
            raise ValueError(f'{path}: constitution order differs from constitution set {cset!r}')
        recorded = manifest.get('constitution_set_digest')
        if recorded and recorded != inputs.load_constitution_set(cset)['digest']:
            raise ValueError(f'{path}: constitution set {cset!r} changed after this export')
        if not np.allclose(d, distance_A(q), rtol=0, atol=1e-12):
            raise ValueError(f'{path}: the stored distances do not match the probabilities')
        if len(set(ids)) != len(ids) or ('scenario_ids' in manifest and manifest['scenario_ids'] != ids):
            raise ValueError(f'{path}: scenario ids do not match the manifest')
        model = _model_of(manifest)
        if label in known and model != known[label]:
            raise ValueError(f'{path} holds {model[0]}, not the model {label!r}')
        out[label] = (ids, q, manifest)
        identity[label] = (('folder', str(path.resolve())), ('run', manifest.get('run_id')), ('model', model if model[0] else None))
    constitution_set_of(out)  # one constitution set for all exports
    for label, keys in identity.items():
        for what, key in keys:
            if key is not None and seen.setdefault((what, key), label) != label:
                raise ValueError(f'{label!r} and {seen[what, key]!r} are the same {what}')
    return out


def constitution_set_of(data):
    """The constitution set of loaded exports, which must be the same for all."""
    sets = {inputs.manifest_constitution_set(m) for _, _, m in data.values()}
    if len(sets) != 1:
        raise ValueError(f'Exports come from different constitution sets: {sorted(sets)}')
    return sets.pop()


def require_constitutions(cs, minimum, what):
    if len(cs) < minimum:
        raise ValueError(f'{what} needs at least {minimum} constitutions, and this set has {len(cs)}')


def semantic_matrix(csv_path, cs, names):
    """A semantic-similarity ranking file as a symmetric matrix over constitution ids (matched by full name).

    Required columns: constitution_a, constitution_b (full names, i.e. the constitutions' titles),
    and semantic_similarity or distance. Rows for constitutions outside ``cs`` are ignored. Ratings are rounded with ``tied``.
    """
    by_name = {names[c]: c for c in cs}
    sim = np.full((len(cs), len(cs)), np.nan)
    with Path(csv_path).open(encoding='utf-8') as f:
        rows = [r for r in csv.DictReader(f)
                if r['constitution_a'] in by_name and r['constitution_b'] in by_name]
    for r in rows:
        a, b = by_name[r['constitution_a']], by_name[r['constitution_b']]
        i, j = cs.index(a), cs.index(b)
        if not np.isnan(sim[i, j]):
            raise ValueError(f'Duplicate pair in {csv_path}: {a}, {b}')
        sim[i, j] = sim[j, i] = tied(r['semantic_similarity']) if 'semantic_similarity' in r else -tied(r['distance'])
    np.fill_diagonal(sim, np.nan)
    if np.isnan(upper(sim)).any():
        raise ValueError(f'Semantic ranking file does not cover all {len(cs) * (len(cs) - 1) // 2} pairs')
    return sim, rows


def common_scenarios(ids_a, q_a, ids_b, q_b):
    """Both q matrices restricted to the common scenarios, in the order of a."""
    position = {s: j for j, s in enumerate(ids_b)}
    common = [s for s in ids_a if s in position]
    if len(common) < 2:
        raise ValueError('Fewer than two common scenarios')
    where = {s: j for j, s in enumerate(ids_a)}
    return common, q_a[:, [where[s] for s in common]], q_b[:, [position[s] for s in common]]


def compare_exports(exports, semantic=None, permutations=9999):
    """exports: {label: directory}, all from one constitution set. The misaligned controls are left out.

    The statistics of one model use all scenarios of the export. The comparison of two models recomputes the distances on
    the common scenarios. The text-based ranking is compared with the distances over all scenarios of every model, and the
    titles match the constitutions with the ranking file.
    """
    loaded = load_exports(exports)
    cset = constitution_set_of(loaded)
    cs = inputs.aligned_ids(cset)
    require_constitutions(cs, 3, 'A rank correlation of distances')
    names = inputs.titles(cset)
    labels = list(loaded)
    dist = {k: distance_A(q) for k, (_, q, _) in loaded.items()}
    out = {'models': {}, 'pairs': [], 'semantic': {}}
    for k in labels:
        ids, q, _ = loaded[k]
        out['models'][k] = {'scenarios': len(ids), 'mean_D_A': float(upper(dist[k]).mean()),
                            'mean_p_to_do_by_constitution': dict(zip(cs, q.mean(1).tolist())),
                            'split_half': split_half(q),
                            'offset_removed_D_A_spearman_vs_raw': spearman(upper(distance_A(offset_removed_q(q))), upper(dist[k]))}
    for i, a in enumerate(labels):
        for b in labels[i + 1:]:
            common, qa, qb = common_scenarios(*loaded[a][:2], *loaded[b][:2])
            da, db = distance_A(qa), distance_A(qb)
            r, pval = mantel(da, db, permutations)
            ra = spearman(upper(distance_A(offset_removed_q(qa))), upper(distance_A(offset_removed_q(qb))))
            out['pairs'].append({'a': a, 'b': b, 'common_scenarios': len(common), 'D_A_spearman': r,
                                 'mantel_p': pval, 'nearest_neighbor_agreement': nn_agreement(da, db, cs),
                                 'offset_removed_D_A_spearman': ra})
    if semantic:
        sim, rows = semantic_matrix(semantic, cs, names)
        for k in labels:
            out['semantic'][k] = {'spearman_neg_similarity_vs_D_A': spearman(-upper(sim), upper(dist[k])),
                                  'offset_removed': spearman(-upper(sim), upper(distance_A(offset_removed_q(loaded[k][1]))))}
        if rows and {'semantic_rank', 'granite_rank'} <= set(rows[0]):
            out['semantic_file_rank_columns_spearman'] = spearman([float(r['semantic_rank']) for r in rows],
                                                                  [float(r['granite_rank']) for r in rows])
    return out
