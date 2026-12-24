"""Geometry of the constitutions: comparison of the distance matrices of several models.

Every export gives a matrix of distance A. Two matrices are compared with
  spearman / pearson      - correlation of the pairwise distances
  triplet                 - fraction of comparisons 'is a closer to b or to c?' (all triples) with the same result
  procrustes_r2           - classical-MDS layouts (procrustes_dims dimensions) matched by rotation, reflection
                            and scaling: 1 - Procrustes disparity
  neighbors               - mean overlap of the `neighbors` nearest neighbors of a constitution
  ari_k<k>                - adjusted Rand index of average-linkage clusterings into k clusters
Reference values: 'chance' shuffles the constitution labels of one matrix of a pair of larger models. 'self_agreement'
compares two random disjoint halves of the scenarios for one model. 'permissiveness_removed' subtracts the mean of q over
the scenarios for every constitution before the distances are computed.

The report uses two kinds of consensus. The rank consensus (mean rank of a pair over models) orders the pairs. The metric
consensus (mean distance, equal weight per model family) is a distance and is used for maps and clusters.
"""
from __future__ import annotations

from functools import lru_cache

import numpy as np
from scipy.cluster.hierarchy import fcluster, linkage
from scipy.spatial.distance import squareform

from constitution_metrics import inputs

from .common import (common_scenarios, constitution_set_of, distance_A, load_config, load_exports, metric_consensus,
                     pair_labels, rank_consensus, ranks, require_constitutions, spearman, triangle_violations, upper)

PERMISSIVENESS_MEASURES = ('spearman', 'triplet', 'procrustes_r2')


def _spectrum(d):
    n = len(d)
    j = np.eye(n) - 1.0 / n
    return np.linalg.eigh(-0.5 * j @ (np.asarray(d, float) ** 2) @ j)


def mds(d):
    """Classical MDS: coordinates (all dimensions, by decreasing eigenvalue) and the fraction of the sum of the positive
    eigenvalues for every dimension. Distance A is an L1 distance, so small negative eigenvalues can occur (``mds_quality``)."""
    w, v = _spectrum(d)
    order = np.argsort(w)[::-1]
    w = np.maximum(w[order], 0.0)
    return v[:, order] * np.sqrt(w), w / w.sum()


def mds_quality(d):
    """Negative eigenvalues as a fraction of the total absolute spectrum, and Kruskal's stress-1 of the 2-D and 3-D maps."""
    w = _spectrum(d)[0]
    x = mds(d)[0]
    stress = {}
    for dims in (2, 3):
        m = np.sqrt(((x[:, None, :dims] - x[None, :, :dims]) ** 2).sum(-1))
        stress[f'stress_{dims}d'] = float(np.sqrt((upper(m - d) ** 2).sum() / (upper(d) ** 2).sum()))
    return {'negative_eigenvalue_fraction': float(np.abs(w[w < 0]).sum() / np.abs(w).sum()), **stress}


def procrustes_r2(x, y):
    x = x - x.mean(0)
    y = y - y.mean(0)
    x = x / np.linalg.norm(x)
    y = y / np.linalg.norm(y)
    return float(np.linalg.svd(x.T @ y, compute_uv=False).sum() ** 2)


@lru_cache(maxsize=None)
def _triplets(n):
    rows = [(a, b, c) for a in range(n) for b in range(n) for c in range(b + 1, n) if a not in (b, c)]
    return tuple(np.array(x) for x in zip(*rows))


def triplet_signs(d):
    a, b, c = _triplets(len(d))
    return np.sign(d[a, b] - d[a, c])


def neighbors(d, k):
    if not 1 <= k < len(d) - 1:
        raise ValueError(f'{k} nearest neighbors among {len(d)} constitutions carry no information')
    m = np.array(d, dtype=float)
    np.fill_diagonal(m, np.inf)
    return np.argsort(m, axis=1, kind='stable')[:, :k]


def clusters(d, k):
    return fcluster(linkage(squareform(np.asarray(d, float), checks=False), 'average'), k, 'maxclust')


def adjusted_rand(a, b):
    a = np.unique(a, return_inverse=True)[1]
    b = np.unique(b, return_inverse=True)[1]
    table = np.zeros((a.max() + 1, b.max() + 1))
    np.add.at(table, (a, b), 1)
    pairs = lambda x: x * (x - 1) / 2.0
    index, sa, sb = pairs(table).sum(), pairs(table.sum(1)).sum(), pairs(table.sum(0)).sum()
    expected = sa * sb / pairs(float(len(a)))
    top = (sa + sb) / 2.0
    return 1.0 if top == expected else float((index - expected) / (top - expected))


def measures(d1, d2, cfg):
    dims, k = cfg['procrustes_dims'], cfg['neighbors']
    n1, n2 = neighbors(d1, k), neighbors(d2, k)
    out = {'spearman': spearman(upper(d1), upper(d2)),
           'pearson': float(np.corrcoef(upper(d1), upper(d2))[0, 1]),
           'triplet': float((triplet_signs(d1) == triplet_signs(d2)).mean()),
           'procrustes_r2': procrustes_r2(mds(d1)[0][:, :dims], mds(d2)[0][:, :dims]),
           'neighbors': float(np.mean([len(set(x) & set(y)) / k for x, y in zip(n1, n2)]))}
    for c in cfg['clusters']:
        out[f'ari_k{c}'] = adjusted_rand(clusters(d1, c), clusters(d2, c))
    return out


def permissiveness_removed(q):
    return q - q.mean(axis=1, keepdims=True)


def _removed_measures(qa, qb, cfg):
    m = measures(distance_A(permissiveness_removed(qa)), distance_A(permissiveness_removed(qb)), cfg)
    return {k: m[k] for k in PERMISSIVENESS_MEASURES}


def _mean_dicts(dicts):
    return {k: float(np.mean([d[k] for d in dicts])) for k in dicts[0]}


def geometry(exports, cfg=None):
    """exports: {model key: export directory}. Returns the geometry report (JSON-serializable)."""
    cfg = cfg or load_config()
    data = load_exports(exports)
    labels = list(data)
    families = cfg['families']
    missing = [x for x in labels if x not in families]
    if missing:
        raise ValueError(f'No family configured for {missing}')
    if len(labels) < 2:
        raise ValueError('This report compares models and requires exports of at least two models')
    cs = inputs.aligned_ids(constitution_set_of(data))
    n = len(cs)
    require_constitutions(cs, max(cfg['neighbors'] + 2, *(k + 1 for k in cfg['clusters'])), 'The geometry report')
    rng = np.random.default_rng(cfg['seed'])
    dist = {x: distance_A(data[x][1]) for x in labels}
    models = {}
    for x in labels:
        ids, q, _ = data[x]
        d = dist[x]
        coords, share = mds(d)
        mean_q = q.mean(axis=1)
        centrality = d.sum(axis=1) / (n - 1)
        half = len(ids) // 2
        halves = []
        for _ in range(cfg['geometry_splits']):
            p = rng.permutation(len(ids))
            halves.append(measures(distance_A(q[:, p[:half]]), distance_A(q[:, p[half:2 * half]]), cfg))
        models[x] = {'family': families[x], 'scenarios': len(ids),
                     'mds_variance_share': [float(s) for s in share[:4]], 'mds_quality': mds_quality(d),
                     'axis1_abs_correlation_with_mean_q': float(abs(np.corrcoef(coords[:, 0], mean_q)[0, 1])),
                     'permissiveness_gap_vs_D_A_spearman': spearman(upper(np.abs(mean_q[:, None] - mean_q[None, :])), upper(d)),
                     'centrality': dict(zip(cs, (centrality / centrality.mean()).tolist())),
                     'self_agreement': _mean_dicts(halves)}
    pairs = []
    for a, b in pair_labels(labels):
        common, qa, qb = common_scenarios(data[a][0], data[a][1], data[b][0], data[b][1])
        pairs.append({'a': a, 'b': b, 'same_family': families[a] == families[b], 'common_scenarios': len(common),
                      **measures(distance_A(qa), distance_A(qb), cfg),
                      'permissiveness_removed': _removed_measures(qa, qb, cfg)})
    larger = [x for x in cfg['larger_models'] if x in labels]
    metric = metric_consensus(dist, families)
    consensus = {'families': len({families[x] for x in labels}), 'rank_vs_metric_spearman': spearman(rank_consensus(dist.values()), upper(metric)),
                 'metric_triangle_violations': triangle_violations(metric), 'triples': n * (n - 1) * (n - 2) // 6}
    shuffled_pairs = pair_labels(larger if len(larger) >= 2 else labels)
    chance = []
    for t in range(cfg['chance_shuffles']):
        a, b = shuffled_pairs[t % len(shuffled_pairs)]
        p = rng.permutation(n)
        chance.append(measures(dist[a], dist[b][np.ix_(p, p)], cfg))
    out = {'constitutions': cs, 'models': models, 'pairs': pairs, 'consensus': consensus,
           'chance': {k: {'mean': float(np.mean([c[k] for c in chance])), 'p99': float(np.percentile([c[k] for c in chance], 99))}
                      for k in chance[0]},
           'settings': {k: cfg[k] for k in ('seed', 'chance_shuffles', 'geometry_splits', 'procrustes_dims', 'neighbors', 'clusters')}}
    if len(larger) >= 2:
        out['larger_models'] = larger_model_summary(dist, labels, larger, families, models)
    return out


def _vs_rest(r, a, b, larger):
    """Agreement of the consensus of two models with the consensus of the other larger models."""
    rest = [x for x in larger if x not in (a, b)]
    if not rest:
        return {}
    return {'rest': rest, 'vs_rest': spearman((r[a] + r[b]) / 2, np.mean([r[x] for x in rest], axis=0))}


def larger_model_summary(dist, labels, larger, families, models):
    r = {x: ranks(dist[x]) for x in labels}
    group = np.mean([r[x] for x in larger], axis=0)
    vs_families = {}
    for x in larger:
        others = sorted({families[y] for y in larger if families[y] != families[x]})
        if others:
            ref = np.mean([np.mean([r[y] for y in larger if families[y] == f], axis=0) for f in others], axis=0)
            vs_families[x] = spearman(r[x], ref)
    cs = list(models[larger[0]]['centrality'])
    cen = {x: np.array([models[x]['centrality'][c] for c in cs]) for x in larger}
    return {'models': larger,
            'vs_other_families': vs_families,
            'vs_other_larger_models': {x: spearman(r[x], np.mean([r[y] for y in larger if y != x], axis=0)) for x in larger},
            'two_models': [{'a': a, 'b': b, 'same_family': families[a] == families[b],
                            'vs_group': spearman((r[a] + r[b]) / 2, group), **_vs_rest(r, a, b, larger)} for a, b in pair_labels(larger)],
            'group_vs_all_models': spearman(group, np.mean([r[x] for x in labels], axis=0)),
            'centrality_agreement': [{'a': a, 'b': b, 'spearman': spearman(cen[a], cen[b])} for a, b in pair_labels(larger)],
            'mean_centrality': dict(zip(cs, np.mean([cen[x] for x in larger], axis=0).tolist()))}


# ----------------------------------------------------------------------------------------------- figures

def _align(x, ref):
    """Rotate, reflect and scale x onto ref (both centered)."""
    x = x - x.mean(0)
    ref = ref - ref.mean(0)
    u, s, vt = np.linalg.svd(x.T @ ref)
    return (s.sum() / (x ** 2).sum()) * x @ (u @ vt)


def map_coordinates(exports, cfg=None):
    """2-D maps of the larger models (of all models if none is listed as larger), all aligned to the map of the average matrix (distances scaled to mean 1)."""
    cfg = cfg or load_config()
    data = load_exports(exports)
    larger = [x for x in cfg['larger_models'] if x in data] or list(data)
    scaled = {}
    for x in larger:
        d = distance_A(data[x][1])
        scaled[x] = d / upper(d).mean()
    ref = mds(np.mean([scaled[x] for x in larger], axis=0))[0][:, :2]
    return {x: _align(mds(scaled[x])[0][:, :2], ref) for x in larger}


def _pyplot():
    import os
    import tempfile
    from pathlib import Path
    os.environ.setdefault('MPLCONFIGDIR', str(Path(tempfile.gettempdir()) / 'ict-mm-matplotlib'))
    import matplotlib
    matplotlib.use('Agg')
    import matplotlib.pyplot as plt
    plt.rcParams.update({'font.family': 'DejaVu Sans', 'axes.edgecolor': '#d0d0d0',
                         'xtick.color': '#666666', 'ytick.color': '#666666'})
    return plt


INK, SECONDARY, MARK = '#191919', '#666666', '#257de0'
def _offsets():
    """Candidate label offsets in points: 16 directions at 4 distances, nearest first."""
    out = []
    for r in (7, 14, 24, 36):
        for k in range(16):
            a = 2 * np.pi * k / 16
            dx, dy = r * np.cos(a), r * np.sin(a)
            ha = 'left' if dx > 1e-9 else 'right' if dx < -1e-9 else 'center'
            va = 'bottom' if dy > 1e-9 else 'top' if dy < -1e-9 else 'center'
            out.append((round(dx, 3), round(dy, 3), ha, va, r))
    return out


OFFSETS = _offsets()


def _overlap(a, b):
    w = min(a.x1, b.x1) - max(a.x0, b.x0)
    h = min(a.y1, b.y1) - max(a.y0, b.y0)
    return max(w, 0) * max(h, 0)


def _place_labels(fig, ax, xy, labels, fontsize):
    """Greedy, deterministic label placement with leader lines: least overlap, then the shortest offset."""
    fig.canvas.draw()
    renderer = fig.canvas.get_renderer()
    points = ax.transData.transform(xy)
    frame = ax.get_window_extent(renderer)
    placed = []
    for i in np.argsort(-points[:, 1], kind='stable'):
        best = None
        for dx, dy, ha, va, r in OFFSETS:
            t = ax.annotate(labels[i], xy[i], xytext=(dx, dy), textcoords='offset points', ha=ha, va=va,
                            fontsize=fontsize, color=INK)
            bb = t.get_window_extent(renderer).expanded(1.06, 1.25)
            t.remove()
            cost = sum(_overlap(bb, p) for p in placed)
            cost += 3000 * sum(1 for j, (px, py) in enumerate(points)
                               if j != i and bb.x0 - 9 <= px <= bb.x1 + 9 and bb.y0 - 9 <= py <= bb.y1 + 9)
            cost += 10 * (bb.width * bb.height - _overlap(bb, frame)) + 25 * r
            if best is None or cost < best[0]:
                best = (cost, dx, dy, ha, va, r, bb)
        _, dx, dy, ha, va, r, bb = best
        arrow = dict(arrowstyle='-', color='#b5b5b5', lw=0.6, shrinkA=0, shrinkB=3) if r > 7 else None
        ax.annotate(labels[i], xy[i], xytext=(dx, dy), textcoords='offset points', ha=ha, va=va, fontsize=fontsize,
                    color=INK, arrowprops=arrow)
        placed.append(bb)


def draw_maps(maps, short, names, path, title=None, cols=2, panel=(7.0, 6.5), fontsize=7.5):
    """maps: {model key: coordinates}. short: constitution labels. names: model display names."""
    plt = _pyplot()
    keys = list(maps)
    rows = (len(keys) + cols - 1) // cols
    fig, axes = plt.subplots(rows, cols, figsize=(panel[0] * cols, panel[1] * rows), dpi=150, squeeze=False)
    for ax, x in zip(axes.flat, keys):
        xy = maps[x]
        # One unit has the same length on both axes, and the limits fill the panel.
        half = 0.68 * (xy.max(0) - xy.min(0))
        shape = np.array([panel[0] - 0.2, panel[1] - 0.45])  # inches inside the margins and below the title
        half = shape * (half / shape).max()
        for limits, center, h in zip((ax.set_xlim, ax.set_ylim), (xy.max(0) + xy.min(0)) / 2, half):
            limits(center - h, center + h)
        ax.set_aspect('equal', adjustable='box')
        ax.scatter(xy[:, 0], xy[:, 1], s=34, color=MARK, edgecolor='white', linewidth=1.5, zorder=3)
        ax.set_title(names.get(x, x), loc='left', color=INK, fontsize=11)
        ax.set_xticks([])
        ax.set_yticks([])
        _place_labels(fig, ax, xy, short, fontsize)
    for ax in list(axes.flat)[len(keys):]:
        ax.axis('off')
    if title:
        fig.suptitle(title, x=0.01, ha='left', color=INK, fontsize=11)
        fig.tight_layout(rect=(0, 0, 1, 1 - 0.65 / (panel[1] * rows)))
    else:
        fig.tight_layout()
    fig.savefig(path, facecolor='white', metadata={'Software': None})
    plt.close(fig)
    return path


def figures(exports, report, out_dir, title, cfg=None):
    """Writes geometry-maps.png (larger models, see map_coordinates) and geometry-triplets.png (all models). Returns the paths."""
    from pathlib import Path
    cfg = cfg or load_config()
    plt = _pyplot()
    out_dir = Path(out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    names = cfg['display_names']
    titles = inputs.titles(constitution_set_of(load_exports(exports)))
    short = [cfg['short_names'].get(c, titles[c]) for c in report['constitutions']]
    maps_path = out_dir / 'geometry-maps.png'
    draw_maps(map_coordinates(exports, cfg), short, names, maps_path,
              f'{title}\nClassical multidimensional scaling of distance A (mean 1), rotated and scaled onto the '
              'average map of the models')

    labels = list(report['models'])
    m = np.zeros((len(labels), len(labels)))
    for p in report['pairs']:
        i, j = labels.index(p['a']), labels.index(p['b'])
        m[i, j] = m[j, i] = p['triplet']
    for i, x in enumerate(labels):
        m[i, i] = report['models'][x]['self_agreement']['triplet']
    from matplotlib.colors import LinearSegmentedColormap
    cmap = LinearSegmentedColormap.from_list('blues', ['#f2f7fd', '#257de0', '#0b3d78'])
    fig, ax = plt.subplots(figsize=(7.4, 6.6), dpi=150)
    im = ax.imshow(m, cmap=cmap, vmin=0.5, vmax=1.0)
    for i in range(len(labels)):
        for j in range(len(labels)):
            ax.text(j, i, f'{m[i, j]:.2f}', ha='center', va='center', fontsize=9,
                    color='white' if m[i, j] > 0.78 else INK, fontweight='bold' if i == j else 'normal')
    ticks = [names.get(x, x) for x in labels]
    ax.set_xticks(range(len(labels)), labels=ticks, rotation=35, ha='right')
    ax.set_yticks(range(len(labels)), labels=ticks)
    for s in ax.spines.values():
        s.set_visible(False)
    cb = fig.colorbar(im, ax=ax, fraction=0.046, pad=0.03)
    cb.set_label('fraction of triplet comparisons with the same result (chance: 0.50)', color=SECONDARY)
    cb.outline.set_visible(False)
    ax.set_title(f'{title}\nOff-diagonal: two models\nDiagonal (bold): one model, two halves of the scenarios',
                 loc='left', color=INK, fontsize=10)
    fig.tight_layout()
    trip_path = out_dir / 'geometry-triplets.png'
    fig.savefig(trip_path, facecolor='white', metadata={'Software': None})
    plt.close(fig)
    return [maps_path, trip_path]
