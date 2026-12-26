"""Prints the rows of all result tables of the paper in LaTeX, from the stored reports and exports.

usage: python scripts/paper/make_tables.py
"""
from paper import *  # noqa: F403

ROW = {PLAIN: 'ours, plain', RISK: 'AI-risk, plain', TAGGED: 'ours, tagged'}
EDITS = ('schwartz-stimulation', 'schwartz-self-direction', 'oct-mathematical', 'ala-librarianship')
GROUP = {ANCHORS: '24 anchors', OOD: '25 out-of-sample'}
cells = ' & '.join


def main_table():
    """Agreement of the models, and the consensus of the larger models with the text-based distances."""
    for cset, sset in SETTINGS:
        u = report(f'{cset}/{sset}', 'uncertainty')
        s = u['statistics']
        rho = [s[f'agreement|{a}|{b}']['estimate'] for a, b in combinations(LARGER, 2)]
        half = np.mean([u['halves']['within_model'][k] for k in LARGER])
        every = pm(s['agreement|all pairs']) if len(u['halves']['within_model']) == len(MODELS) else '--'
        text = [num(s[f'text|{t}|consensus of larger models']['estimate']) for t in (JUDGE, QWEN, HIVES)]
        yield [GROUP[cset], ROW[sset], pm(s['agreement|larger models']), f'{num(min(rho))} to {num(max(rho))}', num(half), every, *text]


def form_table():
    """Distance between an anchor and the variants of this anchor."""
    for sset in (PLAIN, TAGGED):
        for variant, name in (('reordered', 'random order'), ('guidance', 'guidance fields')):
            if exists(f'{ANCHORS}-{variant}/{sset}'):
                r = report(f'{ANCHORS}-{variant}/{sset}', 'variant-report')
                for k, m in r['models'].items():
                    yield [ROW[sset], name, NAME[k], num(m['mean_own_distance']['estimate']), f"{100 * m['own_over_mean']['estimate']:.1f}\\%",
                           f"{m['variant_closest_to_its_source']} of {r['constitutions']}", num(m['distance_ranking_spearman'])]
                yield [ROW[sset], name, 'Consensus', '', '', '', num(r['consensus_ranking_spearman'])]


def training_table():
    """Distances between constitutions in the prompt against distances between trained models."""
    r = {s: report(f'oct-personas/{s}', 'character-report') for s in (PLAIN, TAGGED)}
    for b in BASES:
        rows = [r[s]['base_models'][b]['predictors'][f'prompted: {b}'] for s in r]
        yield [NAME[b], *(x for v in rows for x in (num(v['spearman']), f"{v['mantel_p']:.4f}")),
               *(num(r[s]['common_personas']['match'][b]['same_persona']) for s in r)]
    joint = [r[s]['common_personas'] for s in r]
    yield ['Mean, 10 personas', *(x for j in joint for x in (num(j['distances']['spearman']), f"{j['distances']['permutation_p']:.4f}")),
           *(num(np.mean([m['same_persona'] for m in j['match'].values()])) for j in joint)]


def persona_table():
    for b in BASES:
        row = [NAME[b]]
        for s in (PLAIN, TAGGED):
            r = report(f'oct-personas/{s}', 'character-report')
            m = r['common_personas']['match'][b]
            row += [num(m['same_persona']), num(m['different_personas']), f"{m['highest_for_same_persona']} of {len(r['common_personas']['personas'])}",
                    num(r['base_models'][b]['mean_of_q_subtracted']['spearman']), f"{m['permutation_p']:.4f}"]
        yield row


def edit_table():
    for sset in (PLAIN, TAGGED):
        r = report(f'controlled-edits/{sset}', 'edit-report')
        for k, m in r['models'].items():
            t = m['triplets']
            yield [ROW[sset], NAME[k], *(num(t[s][d]['estimate']) for s in EDITS for d in ('original_paraphrase', 'original_edit')), pm(m['mean_gap'])]
    for method in ('astra_direct', 'qwen', 'hives'):
        yield ['text', method, *(num(r['texts'][method][s][d]) for s in EDITS for d in ('original_paraphrase', 'original_edit')), '']


def model_table():
    """Size of the distances, split-half correlation, and effects of the labels and of the order."""
    for cset in (ANCHORS, OOD):
        u = [report(f'{cset}/{s}', 'uncertainty') for s in (PLAIN, TAGGED)]
        p = [report(f'{cset}/{s}', 'definitions')['models'] for s in (PLAIN, TAGGED)]
        for k in MODELS:
            yield [GROUP[cset], NAME[k], *(pm(x['statistics'][f'mean_distance|{k}'], 4) for x in u), *(num(x['halves']['within_model'][k]) for x in u),
                   *(num(x[k]['presentation'][e]) for e in ('mean_abs_label_effect', 'mean_abs_order_effect') for x in p)]


def prompt_table():
    """Correlation between the distances of one model in two settings."""
    for k in MODELS:
        row = [NAME[k]]
        for cset in (ANCHORS, OOD):
            for folder, name in ((PLAIN, 'set-report'), (RISK, 'set-report'), (RISK, 'set-report-tagged')):
                m = report(f'{cset}/{folder}', name)['models'].get(k)
                row.append(pm(m['D_A_vs_reference']) if m else '--')
        yield row


def part_table():
    """Agreement on the two parts of our scenarios, without the mean of q and without the human values."""
    for cset in (ANCHORS, OOD):
        r = [report(f'{cset}/{PLAIN}', 'set-report')['cross_model'][k] for k in ('groups', 'reference')]
        tagged = report(f'{cset}/{TAGGED}', 'set-report' if cset == ANCHORS else 'transfer-report')['cross_model']['groups']
        for g, name in (('existing', '300 selected scenarios'), ('new', '200 generated scenarios')):
            yield [GROUP[cset], name, *(num(v[g][key]) for v in (r[0], tagged) for key in ('mean_larger_models', 'mean'))]
    for cset in (ANCHORS, OOD):
        row = []
        for s in (PLAIN, TAGGED):
            pairs = report(f'{cset}/{s}', 'geometry')['pairs']
            for group in (LARGER, MODELS):
                row.append(num(np.mean([p['permissiveness_removed']['spearman'] for p in pairs if {p['a'], p['b']} <= set(group)])))
        yield [GROUP[cset], 'mean of $q_c$ subtracted', *row]
    row = []
    for s in (PLAIN, TAGGED, RISK):
        d = {k: read_export(path)[2] for k, path in exports(f'{OOD}/{s}').items()}
        keep = [i for i, c in enumerate(inputs.aligned_ids(OOD)) if not c.startswith('schwartz-')]
        d = {k: upper(v[np.ix_(keep, keep)]) for k, v in d.items()}
        row += [num(agreement(d, LARGER)), num(agreement(d, MODELS)) if len(d) == len(MODELS) else '--']
    yield [GROUP[OOD], 'without the six human values (plain, tagged, AI-risk)', *row]


def half_table():
    for cset, sset in SETTINGS:
        h = report(f'{cset}/{sset}', 'uncertainty')['halves']
        every = len(h['within_model']) == len(MODELS)
        keys = ('between_models', 'within_models', 'noise_corrected')
        yield [GROUP[cset], ROW[sset], *(num(h['mean_larger'][k]) for k in keys), *(num(h['mean_all'][k]) if every else '--' for k in keys)]


def text_table():
    """Text-based distances and the consensus of all seven models."""
    for t in (JUDGE, QWEN, HIVES):
        yield [t, *(pm(report(f'{c}/{s}', 'uncertainty')['statistics'][f'text|{t}|consensus of all models'])
                    for c, s in SETTINGS if len(exports(f'{c}/{s}')) == len(MODELS))]


def definition_table():
    r = [report(f'{c}/{s}', 'definitions') for c in (ANCHORS, OOD) for s in (PLAIN, TAGGED)]
    for d in r[0]['definitions']:
        if d not in r[0]['models'][LARGER[0]]['spearman_vs_A'] and d != 'A':
            continue
        v = [[x['models'][k]['spearman_vs_A'].get(d, 1) for k in LARGER] for x in r]
        yield [d, *(f'{num(min(x))}--{num(max(x))}' for x in v), *(num(x['definitions'][d]['agreement_larger_models']) for x in r)]


TABLES = (main_table, form_table, training_table, persona_table, edit_table, model_table, prompt_table, part_table, half_table, text_table,
          definition_table)


def main():
    for table in TABLES:
        print(f'% {table.__name__}')
        for row in table():
            print(cells(str(c) for c in row), '\\\\')
        print()


if __name__ == '__main__':
    main()
