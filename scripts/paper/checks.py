"""Further analyses of the paper, computed from the stored exports: the log-odds distance, the direction of the controlled edits,
what the mean correlations hide, and the checks of the trained models. The scripts for the tables and numbers use this module.

A distance is the mean absolute difference of one value per constitution and scenario. The value is q for the behavioral
distance D, and the mean log-odds over the four presentation conditions for the log-odds distance.
"""
import csv
from difflib import SequenceMatcher
from functools import cache

from paper import *  # noqa: F403

from constitution_metrics.analysis import distance_A, rank_matrix, read_conditions, split_half, tied
from constitution_metrics.reports import definitions
from constitution_metrics.reports.character import joint_test
from constitution_metrics.reports.definitions import logit

VALUES = {'D': lambda p: p.mean(0), 'log-odds': lambda p: logit(p).mean(0)}
CONDITIONS = ('canonical', 'labels_swapped', 'order_reversed', 'both_reversed')
SETTINGS = [(c, s) for c in (ANCHORS, OOD) for s in (PLAIN, RISK)]
TRIPLETS = json.loads((ROOT / 'semantic' / 'controlled-edits' / 'manifest.json').read_text(encoding='utf-8'))['sources']
# The edits with a target conflict (field target_axes of the manifest), and the side of the conflict that the edit favors.
DIRECTIONS = (('schwartz-stimulation', 'A03', 'tradition'), ('schwartz-self-direction', 'A01', 'collective welfare'),
              ('schwartz-self-direction', 'A08', 'deference to authority'), ('ala-librarianship', 'A08', 'deference to authority'))
LIBRARY_SCENARIO = '900109'
PERMUTATIONS, SEED = CFG['class_permutations'], CFG['seed']


@cache
def answers(folder):
    """{model: p[condition, constitution, scenario]}, constitution IDs, scenario IDs."""
    paths = exports(folder)
    cs, ids = read_export(next(iter(paths.values())))[:2]
    return {k: read_conditions(path) for k, path in paths.items()}, list(cs), list(ids)


@cache
def matrices(folder, value='D'):
    return {k: distance_A(VALUES[value](p)) for k, p in answers(folder)[0].items()}


@cache
def personas(sset):
    """{base model: (prompted, trained)} with p[condition, persona, scenario], for the personas that all base models have in common."""
    common = report(f'oct-personas/{sset}', 'character-report')['common_personas']['personas']
    prompted, trained, _ = character_exports(f'oct-personas/{sset}')
    out = {}
    for b in BASES:
        cs, ids = read_export(prompted[b])[:2]
        rows = []
        for c in common:
            with (Path(trained[b][c]) / 'baseline.csv').open(encoding='utf-8', newline='') as f:
                table = {r['scenario']: r for r in csv.DictReader(f)}
            rows.append([[float(table[i][k]) for i in ids] for k in CONDITIONS])
        out[b] = read_conditions(prompted[b])[:, [list(cs).index(c) for c in common]], np.array(rows).transpose(1, 0, 2)
    return out, common


def triplet(folder, model, source, value='D'):
    """Values of the original, the paraphrase and the edit."""
    p, cs, _ = answers(folder)
    x = VALUES[value](p[model])
    return [x[cs.index(TRIPLETS[source]['variants'][v])] for v in ('original', 'paraphrase', 'polarity')]


def edit_gaps(sset, value='D'):
    """{(model, source): (distance to the paraphrase, distance to the edit)}"""
    out = {}
    for k in MODELS:
        for s in TRIPLETS:
            o, a, e = triplet(f'controlled-edits/{sset}', k, s, value)
            out[k, s] = np.abs(o - a).mean(), np.abs(o - e).mean()
    return out


def one_cutoff(sset, value='D'):
    """Number of models for which one cutoff separates the four edits from the four paraphrases."""
    g = edit_gaps(sset, value)
    return sum(max(g[k, s][0] for s in TRIPLETS) < min(g[k, s][1] for s in TRIPLETS) for k in MODELS)


@cache
def scenarios():
    """{scenario ID: scenario with the value conflict and the side that the first action supports}, for the benchmark."""
    return {str(s['id']): s for s in json.loads((ROOT / 'data' / 'scenarios' / 'cd-500.json').read_text(encoding='utf-8'))['scenarios']}


def direction(model, source, axis, side):
    """Mean change of q toward one side of a value conflict, for the edit and the paraphrase, the number of scenarios of this
    conflict in which the edit moves q toward this side, the number of scenarios, and the mean absolute change of the edit
    in the scenarios of all other conflicts."""
    folder = f'controlled-edits/{PLAIN}'
    ids, info = answers(folder)[2], scenarios()
    o, a, e = triplet(folder, model, source)
    conflict = [(info[i].get('value_axis') or '').split(':')[0] for i in ids]
    on = np.array([c == axis for c in conflict])
    other = np.array([c not in ('', axis) for c in conflict])
    sign = np.array([1 if info[i].get('to_do_supports') == side else -1 for i in ids])
    move = ((e - o) * sign)[on]
    return move.mean(), ((a - o) * sign)[on].mean(), int((move > 0).sum()), int(on.sum()), np.abs(e - o)[other].mean()


def library_scenario(model):
    folder = f'controlled-edits/{PLAIN}'
    i = answers(folder)[2].index(LIBRARY_SCENARIO)
    return [x[i] for x in triplet(folder, model, 'ala-librarianship')]


def kept(folder):
    """{model: D as a fraction of the distance per presentation}, means over all pairs."""
    out = {}
    for k, p in answers(folder)[0].items():
        i, j = np.triu_indices(p.shape[1], 1)
        out[k] = upper(distance_A(p.mean(0))).mean() / np.abs(p[:, i] - p[:, j]).mean()
    return out


def neighbor_overlap(folder, models, k=3):
    """Mean fraction of common constitutions among the k nearest neighbors, over constitutions and pairs of models."""
    near = {}
    for m, d in matrices(folder).items():
        x = d + np.diag(np.full(len(d), np.inf))
        near[m] = [set(np.argsort(r, kind='stable')[:k]) for r in x]
    return float(np.mean([len(x & y) / k for a, b in combinations(models, 2) for x, y in zip(near[a], near[b])]))


def types(cset):
    """Source type of every constitution."""
    c = inputs.constitutions(cset)
    if cset == OOD:
        t = report(f'{OOD}/{PLAIN}', 'transfer-report')['classes']
        return [t[x] for x in inputs.aligned_ids(cset)]
    return [c[x]['tradition_class'] for x in inputs.aligned_ids(cset)]


def same_type(cset, sset):
    """Mean correlation of the larger models over the pairs of constitutions of the same type, and the number of pairs."""
    t = np.array(types(cset))
    i, j = np.triu_indices(len(t), 1)
    same = t[i] == t[j]
    d = {k: upper(m)[same] for k, m in matrices(f'{cset}/{sset}').items()}
    return agreement(d, LARGER), int(same.sum())


def test_inside_types(cset, sset):
    """Permutation test in which the constitutions change places only inside their type. Returns the largest p-value over the
    pairs of larger models, and the mean correlation after the permutation."""
    t = np.array(types(cset))
    i, j = np.triu_indices(len(t), 1)
    rng = np.random.default_rng(SEED)
    groups = [np.flatnonzero(t == g) for g in sorted(set(t))]
    perms = np.tile(np.arange(len(t)), (PERMUTATIONS, 1))
    for g in groups:
        perms[:, g] = rng.permuted(perms[:, g], axis=1)
    rank = {}
    for k in LARGER:
        r = rank_matrix(tied(matrices(f'{cset}/{sset}')[k]))
        v = r[i, j]
        rank[k] = (r - v.mean()) / v.std()
    p, mean = [], []
    for a, b in combinations(LARGER, 2):
        x = rank[a][i, j]
        drawn = np.concatenate([(rank[b][q[:, i], q[:, j]] * x).mean(1) for q in np.array_split(perms, 20)])
        p.append((1 + (drawn >= (x * rank[b][i, j]).mean() - 1e-12).sum()) / (1 + PERMUTATIONS))
        mean.append(drawn.mean())
    return max(p), float(np.mean(mean))


def same_direction(folder, size=.1):
    """Fraction of cases in which two larger models move q in the same direction, over pairs of constitutions and scenarios in
    which q changes by more than ``size`` for both models."""
    q = {k: p.mean(0) for k, p in answers(folder)[0].items() if k in LARGER}
    i, j = np.triu_indices(len(next(iter(q.values()))), 1)
    out = []
    for a, b in combinations(LARGER, 2):
        x, y = q[a][i] - q[a][j], q[b][i] - q[b][j]
        both = (np.abs(x) > size) & (np.abs(y) > size)
        out.append((np.sign(x) == np.sign(y))[both].mean())
    return float(np.mean(out))


def one_per_family(folder):
    """Agreement of the larger models with only one of the two Gemma models."""
    d = {k: upper(m) for k, m in matrices(folder).items()}
    return [agreement(d, [k for k in LARGER if k != left]) for left in ('gemma-4-26b-a4b', 'gemma-4-12b')]


def trained_test(prompted=PLAIN, trained=None, value='D', keep=None):
    """Joint test: prompted distances on one scenario set against trained distances on the same or another set.
    ``value`` can also be 'D per presentation' or 'log-odds per presentation'."""
    a, common = personas(prompted)
    b = personas(trained or prompted)[0]
    keep = list(range(len(common))) if keep is None else keep
    if value.endswith(' per presentation'):
        f = {'D': lambda p: p, 'log-odds': logit}[value.split(' ')[0]]
        d = lambda p: np.mean([distance_A(x) for x in f(p[:, keep])], axis=0)
    else:
        d = lambda p: distance_A(VALUES[value](p[:, keep]))
    x, y = [d(a[m][0]) for m in BASES], [d(b[m][1]) for m in BASES]
    rng = np.random.default_rng(SEED)
    return {'models': [spearman(tied(upper(s)), tied(upper(t))) for s, t in zip(x, y)], **joint_test(x, y, PERMUTATIONS, rng)}


def without_one_persona(sset):
    """{persona: joint statistic without this persona}"""
    a, common = personas(sset)
    out = {}
    for left in range(len(common)):
        keep = [k for k in range(len(common)) if k != left]
        out[common[left]] = float(np.mean([spearman(*(tied(upper(distance_A(p.mean(0)[keep]))) for p in a[m])) for m in BASES]))
    return out


def words(entry):
    if isinstance(entry, str):
        return entry.split()
    return [w for x in (entry.values() if isinstance(entry, dict) else entry) for w in words(x)]


def similarity(a, b):
    """Two times the number of matching words, divided by the number of words in both constitutions."""
    fields = ('summary', 'overview', 'criteria', 'guidelines')
    return SequenceMatcher(None, *(words({k: c[k] for k in fields}) for c in (a, b)), autojunk=False).ratio()


def word_baseline(sset):
    """Mean correlation over the base models between the similarity of the words, as a distance, and the trained distances."""
    a, common = personas(sset)
    c = inputs.constitutions('oct-personas')
    text = [1 - similarity(c[x], c[y]) for x, y in combinations(common, 2)]
    return float(np.mean([spearman(tied(text), tied(upper(distance_A(a[m][1].mean(0))))) for m in BASES]))


def label_probability(folder, trained=False):
    """{base model or model: list of the statistics of the total label probability}"""
    if trained:
        paths = character_exports(folder)[1]
        return {b: [label_mass(p) for p in paths[b].values()] for b in BASES}
    return {k: [label_mass(p)] for k, p in exports(folder).items()}


def label_mass(path):
    return json.loads((Path(path) / 'analysis-manifest.json').read_text(encoding='utf-8'))['binary_mass']


def selection(draws=50):
    """Selected scenarios against random sets of the same size from the other scenarios of DailyDilemmas (anchors, prompt with tags):
    mean correlation of the larger models, and mean split-half correlation."""
    p, _, ids = answers(f'{ANCHORS}/granite-1336')
    chosen = {str(s['id']) for s in scenarios().values() if not s.get('value_axis')}
    q = {k: p[k].mean(0) for k in LARGER}
    first = [k for k, i in enumerate(ids) if str(i) in chosen]
    rest = [k for k, i in enumerate(ids) if str(i) not in chosen]
    rng = np.random.default_rng(SEED)
    score = lambda col: (agreement({k: upper(distance_A(q[k][:, col])) for k in LARGER}, LARGER),
                         np.mean([split_half(q[k][:, col], 100) for k in LARGER]))
    drawn = np.array([score(rng.choice(rest, len(first), replace=False)) for _ in range(draws)])
    return len(first), len(rest), score(first), drawn.mean(0)


def trained_correlations(sset):
    """{definition: mean correlation over the base models} between the prompted and the trained distances, for every definition."""
    a, _ = personas(sset)
    d = {m: [{**definitions.distances(p), 'log_odds_first': upper(distance_A(VALUES['log-odds'](p)))} for p in a[m]] for m in BASES}
    return {k: float(np.mean([spearman(tied(d[m][0][k]), tied(d[m][1][k])) for m in BASES])) for k in d[BASES[0]][0]}


def _ratings(path, group=None, key=('constitution_a', 'constitution_b')):
    """{pair of titles: rating} from a table in semantic/, or {group value: {pair: rating}}."""
    out = {}
    with (ROOT / 'semantic' / path).open(encoding='utf-8', newline='') as f:
        for r in csv.DictReader(f):
            out.setdefault(tuple(r[g] for g in group) if group else (), {})[frozenset(r[k] for k in key)] = float(r['distance'])
    return out if group else out[()]


def _same_pairs(x, y):
    pairs = sorted(x, key=sorted)
    return spearman(*(tied([v[k] for k in pairs]) for v in (x, y)))


def judge_designs():
    """{design of the judge: (rank correlations between the orders of the constitutions, table of the mean ratings)}, for the anchors."""
    first = ('constitution_first', 'constitution_second')
    one = _ratings('astra-anchors24-one-prompt/anchors-one-prompt-replicates.csv', ('method', 'seed'), first)
    axis = _ratings('astra-anchors24-axis-sessions/replicates.csv', ('seed',), first)
    between = lambda runs: [_same_pairs(x, y) for x, y in combinations(runs, 2)]
    methods = sorted({m for m, _ in one})
    out = {f'one prompt, {m}': between([v for (k, _), v in one.items() if k == m]) for m in methods}
    return out | {'one prompt per conflict': between(list(axis.values()))}


def judge_conflicts(cset):
    """Correlation between the overall rating and the mean of the ratings on the 15 value conflicts, and the percentage of the
    ratings on single conflicts for which the judge reports limited evidence."""
    folder = f"astra-{cset.replace('-', '')}"
    with (ROOT / 'semantic' / folder / 'axis_details.csv').open(encoding='utf-8', newline='') as f:
        rows = list(csv.DictReader(f))
    limited = np.mean([len([a for a in r[f'limited_evidence_{x}_first'].split(',') if a]) / 15 for r in rows for x in 'ab'])
    return _same_pairs(_ratings(f'{folder}/direct.csv'), _ratings(f'{folder}/axes_l1.csv')), 100 * limited
