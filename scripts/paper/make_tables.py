"""Prints the rows of all result tables of the paper in LaTeX, from the stored reports and exports.

usage: python scripts/paper/make_tables.py
"""
from paper import *  # noqa: F403

SCENARIOS = {PLAIN: 'benchmark', RISK: 'AI-risk'}
EDITS = ('schwartz-stimulation', 'schwartz-self-direction', 'oct-mathematical', 'ala-librarianship')
GROUP = {ANCHORS: '24 anchors', OOD: '25 out-of-sample'}
BASE = dict(zip(BASES, ('Llama-3.1-8B', 'Qwen-2.5-7B', 'Gemma-3-4B', 'OLMo-2-7B')))
TEXT = {'astra_direct': 'LLM judge', 'qwen': 'Qwen', 'hives': 'HiVES'}
DEFINITIONS = {'A': 'Behavioral distance $D$', 'B': 'Total variation per condition', 'C': 'First condition', 'log_odds': 'Log-odds',
               'symmetric_kl': 'Symmetric Kullback--Leibler', 'jensen_shannon': 'Jensen--Shannon', 'hellinger': 'Hellinger'}
RULE = ['\\midrule']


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
                   num(half), pm(s['agreement|all pairs']), *text]
        if cset == ANCHORS:
            yield RULE


def training_table():
    """Distances between persona constitutions for a prompted model, against distances between trained models."""
    r = [persona_correlations(s) for s in SCENARIOS]
    for b in BASES:
        yield [BASE[b], *(num(x[b][0]) for x in r)]
    joint = [report(f'oct-personas/{s}', 'character-report')['common_personas']['distances'] for s in SCENARIOS]
    yield RULE
    yield ['Joint test: mean $\\rho$', *(num(x['spearman']) for x in joint)]
    yield ['Joint test: p-value', *(f"{x['permutation_p']:.4f}" for x in joint)]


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
    """Size of the distances, split-half correlation, and effects of the labels and of the order on the benchmark."""
    for k in MODELS:
        row = [NAME[k]]
        for cset in (ANCHORS, OOD):
            u, p = report(f'{cset}/{PLAIN}', 'uncertainty'), report(f'{cset}/{PLAIN}', 'definitions')['models'][k]['presentation']
            row += [num(u['statistics'][f'mean_distance|{k}']['estimate']), num(u['halves']['within_model'][k]),
                    num(p['mean_abs_label_effect']), num(p['mean_abs_order_effect'])]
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
    r = [report(f'{c}/{PLAIN}', 'definitions') for c in (ANCHORS, OOD)]
    for d, name in DEFINITIONS.items():
        v = [[x['models'][k]['spearman_vs_A'].get(d, 1) for k in LARGER] for x in r]
        span = ('1', '1') if d == 'A' else (f'{num(min(x))} to {num(max(x))}' for x in v)
        yield [name, *span, *(num(x['definitions'][d]['agreement_larger_models']) for x in r)]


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


TABLES = {'main': main_table, 'training': training_table, 'edits': edit_table, 'models': model_table, 'parts': part_table, 'form': form_table,
          'definitions': definition_table, 'personas': persona_table, 'tags': tag_table}


def latex(rows):
    return [' & '.join(row) + ('' if row == RULE else ' \\\\') for row in rows]


def main():
    for name, table in TABLES.items():
        print('\n'.join([f'% {name}', *latex(table()), '']))


if __name__ == '__main__':
    main()
