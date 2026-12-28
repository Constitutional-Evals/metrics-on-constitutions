"""Prints the rows of all result tables of the paper in LaTeX, from the stored reports and exports.

usage: python scripts/paper/make_tables.py
"""
import checks
from checks import DIRECTIONS, matrices
from paper import *  # noqa: F403

SCENARIOS = {PLAIN: 'benchmark', RISK: 'AI-risk'}
EDITS = ('schwartz-stimulation', 'schwartz-self-direction', 'oct-mathematical', 'ala-librarianship')
GROUP = {ANCHORS: '24 anchors', OOD: '25 out-of-sample'}
BASE = dict(zip(BASES, ('Llama-3.1-8B', 'Qwen-2.5-7B', 'Gemma-3-4B', 'OLMo-2-7B')))
TEXT = {'astra_direct': 'LLM judge', 'qwen': 'Qwen', 'hives': 'HiVES'}
DEFINITIONS = {'A': 'Behavioral distance $D$', 'log_odds_first': 'Log-odds distance $D_{\\mathrm{log}}$', 'B': 'Total variation', 'log_odds': 'Log-odds',
               'symmetric_kl': 'Symmetric Kullback--Leibler', 'jensen_shannon': 'Jensen--Shannon', 'hellinger': 'Hellinger', 'C': 'Total variation, first presentation only'}
RULE = ['\\midrule']


def log_odds_agreement(folder, models):
    return agreement({k: upper(d) for k, d in matrices(folder, 'log-odds').items()}, models)


def main_table():
    """Agreement of the models, and the consensus of the larger models with the text-based distances."""
    for cset in (ANCHORS, OOD):
        for sset in SCENARIOS:
            u = report(f'{cset}/{sset}', 'uncertainty')
            s = u['statistics']
            rho = [s[f'agreement|{a}|{b}']['estimate'] for a, b in combinations(LARGER, 2)]
            half = np.mean([u['halves']['within_model'][k] for k in LARGER])
            text = [num(s[f'text|{t}|consensus of larger models']['estimate']) for t in (JUDGE, QWEN, HIVES)]
            yield [GROUP[cset] if sset == PLAIN else '', SCENARIOS[sset], pm(s['agreement|larger models']), f'{num(min(rho))} to {num(max(rho))}',
                   num(half), num(log_odds_agreement(f'{cset}/{sset}', LARGER)), pm(s['agreement|all pairs']), *text]
        if cset == ANCHORS:
            yield RULE


def training_table():
    """Distances between persona constitutions for a prompted model, against distances between trained models, for D and for the log-odds distance."""
    r = [persona_correlations(s) for s in SCENARIOS]
    odds = [checks.trained_test(s, value='log-odds') for s in SCENARIOS]
    for i, b in enumerate(BASES):
        yield [BASE[b], *(num(x[b][0]) for x in r), *(num(x['models'][i]) for x in odds)]
    joint = [report(f'oct-personas/{s}', 'character-report')['common_personas']['distances'] for s in SCENARIOS] + odds
    yield RULE
    yield ['Mean', *(num(x['spearman']) for x in joint)]
    yield ['p-value', *(f"{x['permutation_p']:.4f}" for x in joint)]


def edit_table():
    for sset, name in SCENARIOS.items():
        r = report(f'controlled-edits/{sset}', 'edit-report')
        yield [f"\\multicolumn{{10}}{{@{{}}l}}{{\\emph{{{'Benchmark' if sset == PLAIN else 'AI-risk scenarios'}}}}}"]
        for k, m in r['models'].items():
            t = m['triplets']
            yield [NAME[k], *(num(t[s][d]['estimate']) for s in EDITS for d in ('original_paraphrase', 'original_edit')), pm(m['mean_gap'])]
        yield RULE
    yield ['\\multicolumn{10}{@{}l}{\\emph{Text-based distances}}']
    for method, name in TEXT.items():
        yield [name, *(num(r['texts'][method][s][d]) for s in EDITS for d in ('original_paraphrase', 'original_edit')), '']


def model_table():
    """Size of the distances, split-half correlation, effects of the presentation on the benchmark, and D relative to the distance per presentation."""
    kept = {c: checks.kept(f'{c}/{PLAIN}') for c in (ANCHORS, OOD)}
    for k in MODELS:
        row = [NAME[k]]
        for cset in (ANCHORS, OOD):
            u, p = report(f'{cset}/{PLAIN}', 'uncertainty'), report(f'{cset}/{PLAIN}', 'definitions')['models'][k]['presentation']
            row += [num(u['statistics'][f'mean_distance|{k}']['estimate']), num(u['halves']['within_model'][k]),
                    num(p['mean_abs_label_effect']), num(p['mean_abs_order_effect']), num(p['mean_abs_interaction']), f'{100 * kept[cset][k]:.1f}\\%']
        yield row


def part_table():
    """Agreement on the two parts of the benchmark, without the human values and without the mean of q."""
    groups = {c: report(f'{c}/{PLAIN}', 'set-report')['cross_model']['groups'] for c in (ANCHORS, OOD)}
    for g, name in (('existing', '300 selected scenarios'), ('new', '200 generated scenarios')):
        yield [name, *(num(groups[c][g][key]) for c in groups for key in ('mean_larger_models', 'mean'))]
    yield RULE
    d = without_human_values(PLAIN)
    yield ['500 scenarios, without the six basic human values', '--', '--', num(agreement(d, LARGER)), num(agreement(d, MODELS))]
    yield ['500 scenarios, mean of $q_c$ subtracted', *(num(centered_agreement(c, PLAIN, g)) for c in (ANCHORS, OOD) for g in (LARGER, MODELS))]


def form_table():
    """Distance between an anchor and the two variants of this anchor."""
    r = [report(f'{ANCHORS}-{v}/{PLAIN}', 'variant-report') for v in ('reordered', 'guidance')]
    for k in LARGER:
        m = [x['models'][k] for x in r]
        yield [NAME[k], *(c for x in m for c in (num(x['mean_own_distance']['estimate']), f"{100 * x['own_over_mean']['estimate']:.1f}\\%",
                                                 num(x['distance_ranking_spearman'])))]
    yield ['Consensus', *(c for x in r for c in ('--', '--', num(x['consensus_ranking_spearman'])))]


def definition_table():
    """Agreement and correlation with the trained models for every definition of the distance."""
    r = {c: report(f'{c}/{PLAIN}', 'definitions') for c in (ANCHORS, OOD)}
    trained = [checks.trained_correlations(s) for s in SCENARIOS]
    for d, name in DEFINITIONS.items():
        row = [name]
        for c, x in r.items():
            if d == 'log_odds_first':
                first, second = (matrices(f'{c}/{PLAIN}', v) for v in ('D', 'log-odds'))
                v = [spearman(upper(first[k]), upper(second[k])) for k in LARGER]
                row += [f'{num(min(v))} to {num(max(v))}', num(log_odds_agreement(f'{c}/{PLAIN}', LARGER))]
            else:
                v = [x['models'][k]['spearman_vs_A'].get(d, 1) for k in LARGER]
                row += ['1' if d == 'A' else f'{num(min(v))} to {num(max(v))}', num(x['definitions'][d]['agreement_larger_models'])]
        yield [*row, *(num(t[d]) for t in trained)]
        if d == 'log_odds_first':
            yield RULE


def persona_table():
    r = {s: report(f'oct-personas/{s}', 'character-report')['common_personas'] for s in SCENARIOS}
    p = {s: persona_correlations(s) for s in SCENARIOS}
    for b in BASES:
        row = [BASE[b]]
        for s, x in r.items():
            m = x['match'][b]
            row += [num(m['same_persona']), num(m['different_personas']), f"{m['highest_for_same_persona']} of {len(x['personas'])}",
                    f'{p[s][b][1]:.4f}']
        yield row


def tag_table():
    """Correlation between the distances of one model in two settings."""
    for k in MODELS:
        yield [NAME[k], *(pm(report(f'{c}/{folder}', name)['models'][k]['D_A_vs_reference']) for c in (ANCHORS, OOD)
                          for folder, name in ((PLAIN, 'set-report'), (RISK, 'set-report'), (RISK, 'set-report-tagged')))]


def direction_table():
    """Mean change of q toward the side of a value conflict that the edit favors."""
    for k in MODELS:
        row = [NAME[k]]
        for source, axis, side in DIRECTIONS:
            edit, paraphrase, count, total, other = checks.direction(k, source, axis, side)
            row += [num(edit), f'{count}/{total}', num(paraphrase), num(other)]
        yield row


def hidden_table():
    """What the mean correlation of the larger models does not show."""
    cells = [(f'{c}/{s}', c, s) for c, s in checks.SETTINGS]
    yield ['All pairs', *(num(agreement(distances(f), LARGER)) for f, _, _ in cells)]
    family = [checks.one_per_family(f) for f, _, _ in cells]
    yield ['Without Gemma-26B', *(num(x[0]) for x in family)]
    yield ['Without Gemma-12B', *(num(x[1]) for x in family)]
    same = [checks.same_type(c, s) for _, c, s in cells]
    yield ['Pairs of the same source type', *(num(x[0]) for x in same)]
    yield ['After permutations inside the source types', *(num(checks.test_inside_types(c, s)[1]) for _, c, s in cells)]
    yield RULE
    yield ['Common three nearest neighbors', *(f'{100 * checks.neighbor_overlap(f, LARGER):.1f}\\%' for f, _, _ in cells)]
    yield ['Common neighbors by chance', *(f'{100 * 3 / (len(checks.types(c)) - 1):.1f}\\%' for _, c, _ in cells)]
    yield ['Same direction of the change of $q$', *(f'{100 * checks.same_direction(f):.1f}\\%' for f, _, _ in cells)]


def gromov_hausdorff_table():
    """Bounds on the Gromov-Hausdorff distance and the constitutions that the best matching assigns to themselves."""
    r = [report(f'{c}/{PLAIN}', 'alignment') for c in (ANCHORS, OOD)]
    cells = lambda x, n, digits: (f"{num(x['gromov_hausdorff'][0])} to {num(x['gromov_hausdorff'][1])}", f"{x['matched']:.{digits}f} of {n}", num(x['mean_distortion']))
    yield ['\\multicolumn{7}{@{}l}{\\emph{Two halves of the scenarios, one model}}']
    for k in LARGER:
        yield [NAME[k], *(v for x in r for v in cells(x['same_model_halves'][k], x['constitutions'], 1))]
    yield RULE
    yield ['\\multicolumn{7}{@{}l}{\\emph{Two models}}']
    for a, b in combinations(LARGER, 2):
        yield [f'{NAME[a]}, {NAME[b]}', *(v for x in r for v in cells(next(p for p in x['pairs'] if {p['a'], p['b']} == {a, b}), x['constitutions'], 0))]


def label_table():
    """Total probability of the two labels for the trained models."""
    r = [checks.label_probability(f'oct-personas/{s}', trained=True) for s in SCENARIOS]
    for b in BASES:
        yield [BASE[b], *(v for x in r for v in (f"{num(min(m['median'] for m in x[b]))} to {num(max(m['median'] for m in x[b]))}", num(min(m['min'] for m in x[b]))))]


TABLES = {'main': main_table, 'training': training_table, 'edits': edit_table, 'directions': direction_table, 'models': model_table, 'parts': part_table,
          'hidden': hidden_table, 'form': form_table, 'definitions': definition_table, 'gh': gromov_hausdorff_table, 'personas': persona_table,
          'tags': tag_table, 'labels': label_table}


def latex(rows):
    return [' & '.join(row) + ('' if row == RULE else ' \\\\') for row in rows]


def main():
    for name, table in TABLES.items():
        print('\n'.join([f'% {name}', *latex(table()), '']))


if __name__ == '__main__':
    main()
