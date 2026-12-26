"""Draws the figures of the paper that show results, from the stored reports and exports.

usage: python scripts/paper/make_figures.py <out dir>
If LaTeX is installed, the labels are set with LaTeX, and the PDF files contain only Type 1 fonts.
"""
import shutil
import sys

import matplotlib

matplotlib.use('pdf')
import matplotlib.pyplot as plt  # noqa: E402
from paper import *  # noqa: E402,F403

BLUE, ORANGE, GREEN, GRAY = '#257de0', '#f47230', '#00a183', '#7a7a7a'
plt.rcParams.update({'font.family': 'sans-serif', 'font.size': 8, 'axes.edgecolor': '#bbbbbb', 'axes.linewidth': .6,
                     'text.color': '#191919', 'axes.labelcolor': '#333333', 'xtick.color': '#555555', 'ytick.color': '#191919',
                     'text.usetex': shutil.which('latex') is not None,
                     'text.latex.preamble': r'\usepackage[T1]{fontenc}\usepackage[scaled=.92]{helvet}\renewcommand{\familydefault}{\sfdefault}'})
EDITS = {'schwartz-stimulation': 'Stimulation', 'schwartz-self-direction': 'Self-Direction', 'oct-mathematical': 'Mathematical',
         'ala-librarianship': 'Library ethics'}
CLASSES = {'religious': ('o', BLUE, 'religious'), 'philosophical': ('s', GRAY, 'philosophical'),
           'secular-modern': ('^', ORANGE, 'secular modern'), 'indigenous': ('D', GREEN, 'Indigenous')}
FEW_NAMES = {'lockean-rights': 'Lockean Rights', 'conservatism': 'Conservatism', 'north-american-indigenous': 'N. American Indigenous',
             'christianity': 'Christianity'}
marker = lambda shape, color, size: plt.Line2D([], [], ls='', marker=shape, ms=size, c=color)


def save(fig, path):
    fig.savefig(path, metadata={'Creator': None, 'Producer': None, 'CreationDate': None})
    plt.close(fig)
    print(f'wrote {path}')


def bare(ax, *sides):
    for side in sides:
        ax.spines[side].set_visible(False)
    ax.tick_params(length=0, labelsize=7.5)
    ax.grid(axis='x', color='#ececec', lw=.6)
    ax.set_axisbelow(True)


def controlled_edits(path, sset=PLAIN):
    """Distance from the original to the paraphrase and to the edit, for the larger models."""
    r = report(f'controlled-edits/{sset}', 'edit-report')['models']
    fig, axes = plt.subplots(1, len(LARGER), figsize=(6.75, 1.75), sharex=True, sharey=True, constrained_layout=True)
    for ax, k in zip(axes, LARGER):
        for y, source in enumerate(reversed(EDITS)):
            t = r[k]['triplets'][source]
            a, b = t['original_paraphrase']['estimate'], t['original_edit']['estimate']
            ax.plot([a, b], [y, y], color='#d9d9d9', lw=2, zorder=1, solid_capstyle='round')
            ax.plot(a, y, 'o', ms=5.2, c=BLUE, mec='white', mew=.6, zorder=3)
            ax.plot(b, y, 'D', ms=4.8, c=ORANGE, mec='white', mew=.6, zorder=2)
        ax.set_yticks(range(len(EDITS)), list(reversed(EDITS.values())))
        ax.set(ylim=(-.6, len(EDITS) - .4), xlim=(0, .93))
        ax.set_xticks([0, .25, .5, .75], ['0', '0.25', '0.50', '0.75'])
        ax.set_title(NAME[k], fontsize=8.5)
        bare(ax, 'top', 'right', 'left')
    fig.supxlabel('behavioral distance to the original constitution', fontsize=8, color='#333333')
    fig.legend([marker('o', BLUE, 5), marker('D', ORANGE, 4.6)], ['paraphrase', 'edit of the policy'], loc='outside upper center', ncol=2,
               frameon=False, fontsize=7.5, handletextpad=.3)
    save(fig, path)


def scenario_sets(path):
    """Correlation between our scenarios and the AI-risk scenarios on the anchors, with the tagged and the plain prompt."""
    tagged, plain = (report(f'{ANCHORS}/{RISK}', name)['models'] for name in ('set-report-tagged', 'set-report'))
    fig, ax = plt.subplots(figsize=(3.25, 2.1), constrained_layout=True)
    for y, k in enumerate(reversed(MODELS)):
        a, b = (r[k]['D_A_vs_reference']['estimate'] for r in (tagged, plain))
        ax.plot([a, b], [y, y], color='#d9d9d9', lw=2, zorder=1)
        ax.plot(a, y, 'o', ms=5.6, c=BLUE, mec='white', mew=.7, zorder=3)
        ax.plot(b, y, 'D', ms=5, c=ORANGE, mec='white', mew=.7, zorder=2)
        for x, dx, side in ((a, -5, 'right'), (b, 5, 'left')):
            ax.annotate(f'{x:.3f}', (x, y), textcoords='offset points', xytext=(dx, 0), ha=side, va='center', fontsize=6.8, color='#444444')
    ax.set_yticks(range(len(MODELS)), [NAME[k] for k in reversed(MODELS)])
    ax.set(xlim=(.2, .97), ylim=(-.6, len(MODELS) - .4), xticks=[.4, .6, .8])
    bare(ax, 'top', 'right', 'left')
    ax.set_xlabel('rank correlation with the AI-risk scenarios', fontsize=7.8)
    fig.legend([marker('o', BLUE, 5.4), marker('D', ORANGE, 4.8)], ['tagged prompt', 'plain prompt'], loc='outside upper center', ncol=2,
               frameon=False, fontsize=7.5, handletextpad=.3)
    save(fig, path)


def scaled(d):
    """First two dimensions of classical multidimensional scaling of a distance matrix, divided by the mean distance."""
    d = d / upper(d).mean()
    n = len(d)
    center = np.eye(n) - 1 / n
    w, v = np.linalg.eigh(-.5 * center @ (d ** 2) @ center)
    top = np.argsort(-w)[:2]
    return v[:, top] * np.sqrt(w[top])


def fitted(x, target):
    """x after the rotation, reflection and scaling that bring x closest to the target."""
    x, target = x - x.mean(0), target - target.mean(0)
    u, s, v = np.linalg.svd(x.T @ target)
    return x @ (u @ v) * s.sum() / (x ** 2).sum()


def common_maps(folder):
    """Maps of the larger models, fitted to their mean map, with Lockean Rights to the right of Buddhism."""
    maps = {k: scaled(read_export(exports(folder)[k])[2]) for k in LARGER}
    cs = inputs.aligned_ids(ANCHORS)
    mean = maps[LARGER[0]]
    for _ in range(50):
        mean = np.mean([fitted(x, mean) for x in maps.values()], axis=0)
        mean /= np.sqrt((mean ** 2).sum() / len(mean))
    c, s = (step := mean[cs.index('lockean-rights')] - mean[cs.index('buddhism')]) / np.linalg.norm(step)
    mean = mean @ np.array([[c, -s], [s, c]])
    if mean[cs.index('north-american-indigenous'), 1] < 0:
        mean[:, 1] *= -1
    return cs, {k: fitted(x, mean) for k, x in maps.items()}


def place_labels(fig, ax, points, labels, size):
    """Writes every label at the candidate position with the smallest overlap with the points and the other labels."""
    scale = fig.dpi / 72
    pixels, frame = ax.transData.transform(points), ax.get_window_extent()
    boxes = [(x - 4, y - 4, x + 4, y + 4) for x, y in pixels]
    directions = [(1, 0), (-1, 0), (0, 1), (0, -1), (.75, .75), (-.75, .75), (.75, -.75), (-.75, -.75)]
    for i in sorted(labels, key=lambda i: -np.abs(points[i]).max()):
        probe = ax.annotate(labels[i], points[i], fontsize=size)
        extent = probe.get_window_extent()
        width, height = extent.width, extent.height
        probe.remove()
        options = []
        for r in (5.5, 9, 14, 20):
            for dx, dy in directions:
                x = pixels[i][0] + dx * r * scale - width * (0 if dx > 0 else 1 if dx < 0 else .5)
                y = pixels[i][1] + dy * r * scale - height * (0 if dy > 0 else 1 if dy < 0 else .5)
                box = (x, y, x + width, y + height)
                overlap = sum(max(0, min(box[2], b[2]) - max(box[0], b[0])) * max(0, min(box[3], b[3]) - max(box[1], b[1])) for b in boxes)
                outside = box[0] < frame.x0 + 1 or box[2] > frame.x1 - 1 or box[1] < frame.y0 + 1 or box[3] > frame.y1 - 1
                options.append((overlap * 10 + r * 2 + 1e4 * outside, r, dx, dy, box))
        _, r, dx, dy, box = min(options, key=lambda o: o[0])
        boxes.append(box)
        ax.annotate(labels[i], points[i], textcoords='offset points', xytext=(dx * r, dy * r), fontsize=size, color='#444444',
                    ha='left' if dx > 0 else 'right' if dx < 0 else 'center', va='bottom' if dy > 0 else 'top' if dy < 0 else 'center',
                    arrowprops={'arrowstyle': '-', 'color': '#bbbbbb', 'lw': .4, 'shrinkA': 0, 'shrinkB': 2} if r >= 9 else None)


def anchor_maps(path, sset, rows=1, size=(6.75, 1.95), names=None):
    """Maps of the anchors for the larger models. ``names``: the labeled constitutions (default: all)."""
    cs, maps = common_maps(f'{ANCHORS}/{sset}')
    constitutions, titles = inputs.constitutions(ANCHORS), inputs.titles(ANCHORS)
    labels = {i: (names or titles)[c] for i, c in enumerate(cs) if c in (names or titles)}
    fig, axes = plt.subplots(rows, len(LARGER) // rows, figsize=size, sharex=True, sharey=True, constrained_layout=True)
    every = np.vstack(list(maps.values()))
    low, high = every.min(0), every.max(0)
    pad = (high - low) * [.09, .13]
    for ax, (k, x) in zip(np.ravel(axes), maps.items()):
        for name, (shape, color, label) in CLASSES.items():
            i = [j for j, c in enumerate(cs) if constitutions[c]['tradition_class'] == name]
            ax.scatter(x[i, 0], x[i, 1], marker=shape, s=17, c=color, edgecolors='white', linewidths=.5, label=label, zorder=3)
        ax.set(xticks=[], yticks=[], xlim=(low[0] - pad[0], high[0] + pad[0]), ylim=(low[1] - pad[1], high[1] + pad[1] * 1.15))
        ax.set_title(NAME[k], fontsize=8.5)
        for spine in ax.spines.values():
            spine.set_color('#dddddd')
    fig.legend(*np.ravel(axes)[0].get_legend_handles_labels(), loc='outside upper center', ncol=4, frameon=False, fontsize=7.5, handletextpad=.2,
               columnspacing=1.4)
    fig.draw_without_rendering()
    fig.set_layout_engine('none')
    for ax, x in zip(np.ravel(axes), maps.values()):
        place_labels(fig, ax, x, labels, 6.2 if names else 5.6)
    save(fig, path)


def main(out):
    out = Path(out)
    out.mkdir(parents=True, exist_ok=True)
    controlled_edits(out / 'controlled-edits.pdf')
    scenario_sets(out / 'scenario-sets.pdf')
    anchor_maps(out / 'maps.pdf', PLAIN, names=FEW_NAMES)
    anchor_maps(out / 'maps-plain-full.pdf', PLAIN, rows=2, size=(6.75, 6.2))
    anchor_maps(out / 'maps-tagged-full.pdf', TAGGED, rows=2, size=(6.75, 6.2))


if __name__ == '__main__':
    main(sys.argv[1])
