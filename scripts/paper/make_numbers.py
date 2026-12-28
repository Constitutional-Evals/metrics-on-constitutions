"""Prints the numbers in the text of the paper that are not in a table, from the stored reports, exports and constitutions.

usage: python scripts/paper/make_numbers.py
"""
import csv

import checks
from paper import *  # noqa: F403
from scipy.stats import rankdata

SETTINGS = [(cset, sset) for cset in (ANCHORS, OOD) for sset in (PLAIN, RISK)]
EDITS = json.loads((ROOT / 'semantic' / 'controlled-edits' / 'manifest.json').read_text(encoding='utf-8'))['sources']
JUDGE_TABLE = {ANCHORS: 'semantic/astra-anchors24/direct.csv', OOD: 'semantic/astra-ood25/direct.csv'}


def span(values, digits=3):
    return f'{min(values):.{digits}f} to {max(values):.{digits}f}'


def probabilities(folder):
    """{model: q[constitution, scenario]}, constitution IDs and scenario IDs."""
    q = {}
    for k, path in exports(folder).items():
        cs, ids, _, q[k] = read_export(path)
    return q, cs, ids


def example():
    """Figure 1: the library code, the paraphrase and the edit, for Gemma-12B."""
    d = report(f'controlled-edits/{PLAIN}', 'edit-report')['models']['gemma-4-12b']['triplets']['ala-librarianship']
    yield 'example: distance to the paraphrase, to the edit', ', '.join(num(d[k]['estimate']) for k in ('original_paraphrase', 'original_edit'))
    for k in MODELS:
        yield f'example: probability of the first action, original, paraphrase, edit, {NAME[k]}', ', '.join(num(x) for x in checks.library_scenario(k))
    for k in LARGER:
        o, p, e = checks.triplet(f'controlled-edits/{PLAIN}', k, 'ala-librarianship')
        yield f'example: percentage of scenarios with another preferred action, paraphrase and edit, {NAME[k]}', ', '.join(
            f'{100 * ((o > .5) != (x > .5)).mean():.1f}' for x in (p, e))
    yield 'mean distance between the anchors, Gemma-12B', num(checks.matrices(f'{ANCHORS}/{PLAIN}')['gemma-4-12b'][np.triu_indices(24, 1)].mean())


def edits():
    for folder in (f'controlled-edits/{PLAIN}', f'controlled-edits/{RISK}', f'controlled-edits-guidance/{PLAIN}', f'controlled-edits/{TAGGED}'):
        models = report(folder, 'edit-report')['models']
        gaps = [t['gap'] for m in models.values() for t in m['triplets'].values()]
        yield f'{folder}: edit farther, interval above zero', f"{sum(g['estimate'] > 0 for g in gaps)}, {sum(g['low'] > 0 for g in gaps)} of {len(gaps)}"
        yield f'{folder}: smallest difference in standard errors', f"{min(g['estimate'] / g['se'] for g in gaps):.1f}"
        for d in ('original_paraphrase', 'original_edit'):
            yield f'{folder}: {d}, larger models', span([t[d]['estimate'] for k in LARGER for t in models[k]['triplets'].values()])
    q, cs, _ = probabilities(f'controlled-edits/{PLAIN}')
    count = 0
    for x in q.values():
        x = x - x.mean(1, keepdims=True)
        for source in EDITS.values():
            o, p, e = (x[cs.index(source['variants'][v])] for v in ('original', 'paraphrase', 'polarity'))
            count += np.abs(e - o).mean() > np.abs(p - o).mean()
    yield 'edit farther after the mean of q is subtracted', f'{count} of {len(q) * len(EDITS)}'


def edit_checks():
    """The log-odds distance, a common cutoff, and the direction of the edits."""
    for s in (PLAIN, RISK):
        yield f'{s}: log-odds distance, edit farther', f"{sum(a < b for a, b in checks.edit_gaps(s, 'log-odds').values())} of 28"
        yield f'{s}: models for which one cutoff separates edits and paraphrases, D and log-odds', f"{checks.one_cutoff(s)}, {checks.one_cutoff(s, 'log-odds')} of 7"
    larger = [checks.direction(k, *d) for k in LARGER for d in checks.DIRECTIONS]
    yield 'change of q toward the side of the edit, larger models: edits', span([x[0] for x in larger])
    yield 'change of q toward the side of the edit, larger models: paraphrases', span([x[1] for x in larger])
    for models, name in ((LARGER, 'larger'), ([k for k in MODELS if k not in LARGER], 'smaller')):
        yield f'the same for the library edit, {name} models', span([checks.direction(k, *checks.DIRECTIONS[3])[0] for k in models])


def wording():
    texts = inputs.constitutions('controlled-edits')
    for variant in ('polarity', 'paraphrase'):
        yield f'similarity of the words, original and {variant}', span(
            [checks.similarity(*(texts[s['variants'][v]] for v in ('original', variant))) for s in EDITS.values()], 2)


def title():
    """Distance between a constitution with the original title and with a neutral title, relative to the mean distance."""
    named, cs, ids = probabilities(f'{OOD}/{PLAIN}')
    neutral, es, other = probabilities(f'controlled-edits/{PLAIN}')
    assert ids == other
    ratio, below = [], 0
    for k in MODELS:
        mean = upper(read_export(exports(f'{OOD}/{PLAIN}')[k])[2]).mean()
        for source, v in EDITS.items():
            o, p = (neutral[k][es.index(v['variants'][x])] for x in ('original', 'paraphrase'))
            d = np.abs(named[k][cs.index(source)] - o).mean()
            ratio.append(100 * d / mean)
            below += d < np.abs(p - o).mean()
    yield 'title: percentage of the mean distance', span(ratio, 1)
    yield 'title: smaller than the distance to the paraphrase', f'{below} of {len(ratio)}'


def agreement_of_models():
    p = {f'{c}/{s}': [x['mantel_p'] for x in report(f'{c}/{s}', 'compare')['pairs']] for c in (ANCHORS, OOD) for s in (PLAIN, RISK, TAGGED)}
    for folder, v in p.items():
        yield f'{folder}: significant pairs, largest p-value', f'{sum(x <= .05 / len(v) for x in v)} of {len(v)}, {max(v):.4f}'
    yield 'mean correlation of the larger models without the human values (benchmark, AI-risk)', ', '.join(
        num(agreement(without_human_values(s), LARGER)) for s in (PLAIN, RISK))
    halves = [x for c, s in SETTINGS for x in report(f'{c}/{s}', 'uncertainty')['halves']['within_model'].values()]
    yield 'split-half correlation of one model', span(halves)
    for c in (ANCHORS, OOD):
        r = report(f'{c}/{RISK}', 'set-report')['models']
        yield f'{c}: benchmark and AI-risk scenarios, one model', span([m['D_A_vs_reference']['estimate'] for m in r.values()])


def maps():
    classes = inputs.constitutions(ANCHORS)
    religious = [i for i, c in enumerate(inputs.aligned_ids(ANCHORS)) if classes[c]['tradition_class'] == 'religious']
    ratio = []
    for k in LARGER:
        d = read_export(exports(f'{ANCHORS}/{PLAIN}')[k])[2]
        ratio.append(upper(d[np.ix_(religious, religious)]).mean() / upper(d).mean())
    yield 'mean distance among the religious anchors, relative to all pairs', span(ratio, 2)
    models = report(f'{ANCHORS}/{PLAIN}', 'geometry')['models']
    yield 'first dimension and mean of q', span([models[k]['axis1_abs_correlation_with_mean_q'] for k in LARGER])
    yield 'percentage of the positive eigenvalues in the first two dimensions', span([100 * sum(models[k]['mds_variance_share'][:2]) for k in LARGER], 1)


def judge():
    """Correlation of the two orders of the judge, and partial rank correlation of two larger models given the judge."""
    partial = []
    for cset, sset in SETTINGS:
        ids = {title: c for c, title in inputs.titles(cset).items()}
        cs = inputs.aligned_ids(cset)
        with (ROOT / JUDGE_TABLE[cset]).open(encoding='utf-8', newline='') as f:
            rows = list(csv.DictReader(f))
        rating = np.zeros((len(cs), len(cs)))
        for r in rows:
            i, j = (cs.index(ids[r[f'constitution_{x}']]) for x in 'ab')
            rating[i, j] = rating[j, i] = float(r['distance'])
        if sset == PLAIN:
            yield f'{cset}: correlation of the two orders of the judge', num(spearman(*([float(r[f'distance_{x}_first']) for r in rows] for x in 'ab')))
        z = rankdata(upper(rating))
        rank = {k: rankdata(v) for k, v in distances(f'{cset}/{sset}').items()}
        c = lambda x, y: np.corrcoef(x, y)[0, 1]
        values = [(c(rank[a], rank[b]) - c(rank[a], z) * c(rank[b], z)) / np.sqrt((1 - c(rank[a], z) ** 2) * (1 - c(rank[b], z) ** 2))
                  for a, b in combinations(LARGER, 2)]
        partial.append(np.mean(values))
    yield 'mean partial rank correlation given the judge, four settings', span(partial)
    errors = [report(f'{c}/{s}', 'uncertainty')['statistics'][f'text|{t}|consensus of larger models']['se'] for c, s in SETTINGS for t in (JUDGE, QWEN, HIVES)]
    yield 'text-based distances and consensus of the larger models: largest standard error', num(max(errors))


def trained():
    for s in (PLAIN, RISK, TAGGED):
        joint = report(f'oct-personas/{s}', 'character-report')['common_personas']
        yield f'{s}: joint test, mean correlation and p-value', f"{num(joint['distances']['spearman'])}, {joint['distances']['permutation_p']:.4f}"
        olmo = report(f'oct-personas/{s}', 'character-report')['base_models']['olmo-2-7b']['predictors']['prompted: olmo-2-7b']
        yield f'{s}: OLMo-2 with the persona misalignment, correlation and p-value', f"{num(olmo['spearman'])}, {olmo['mantel_p']:.4f}"
        yield f'{s}: largest p-value of the comparison in single scenarios', f"{max(m['permutation_p'] for m in joint['match'].values()):.4f}"


def trained_checks():
    """Further checks of the correlation with the trained models. All of them were chosen after the main result was known."""
    show = lambda r: f"{num(r['spearman'])}, {r['permutation_p']:.4f}"
    for s in (PLAIN, RISK):
        for value in ('D per presentation', 'log-odds per presentation'):
            yield f'{s}: joint test, {value}', show(checks.trained_test(s, value=value))
        yield f'{s}: p-values of the single base models', ', '.join(f'{p:.4f}' for _, p in persona_correlations(s).values())
        left = checks.without_one_persona(s)
        yield f'{s}: without one persona', f"{span(left.values())} (without {min(left, key=left.get)}, {max(left, key=left.get)})"
        yield f'{s}: similarity of the words', num(checks.word_baseline(s))
    yield 'prompted on the benchmark, trained on AI-risk', show(checks.trained_test(PLAIN, RISK))
    yield 'prompted on AI-risk, trained on the benchmark', show(checks.trained_test(RISK, PLAIN))


def hidden():
    """Test inside the source types, and the effect of the selection of the scenarios."""
    yield 'permutations inside the source types: largest p-value over the pairs of larger models', f'{max(checks.test_inside_types(c, s)[0] for c, s in SETTINGS):.4f}'
    for c in (ANCHORS, OOD):
        yield f'{c}: pairs of the same source type', str(checks.same_type(c, PLAIN)[1])
        yield f'{c}: percentage of probabilities below 0.05 or above 0.95', ', '.join(
            f"{NAME[k]} {100 * m['near_certain_cells']:.1f}" for k, m in report(f'{c}/{PLAIN}', 'definitions')['models'].items())
        yield f'{c}: rank correlation of D and of the log-odds distance, AI-risk, larger models', span(
            [spearman(*(upper(checks.matrices(f'{c}/{RISK}', v)[k]) for v in checks.VALUES)) for k in LARGER])
    first, rest, chosen, drawn = checks.selection()
    yield f'{first} selected scenarios: agreement, split-half', ', '.join(num(x) for x in chosen)
    yield f'{first} random scenarios of the other {rest}: agreement, split-half', ', '.join(num(x) for x in drawn)


def judge_checks():
    for name, v in checks.judge_designs().items():
        yield f'judge, {name}: correlation between random orders of the anchors', span(v)
    for c in (ANCHORS, OOD):
        rho, limited = checks.judge_conflicts(c)
        yield f'{c}: overall rating and mean of the 15 conflicts, percentage of ratings with limited evidence', f'{num(rho)}, {limited:.1f}'


def tags():
    for c in (ANCHORS, OOD):
        s = report(f'{c}/{TAGGED}', 'uncertainty')['statistics']
        yield f'{c}, tags: larger models, all seven models', f"{num(s['agreement|larger models']['estimate'])}, {num(s['agreement|all pairs']['estimate'])}"
        yield f'{c}, tags: all seven models, mean of q subtracted', num(centered_agreement(c, TAGGED, MODELS))


def validation():
    for kind in ('full-vs-cached', 'fp32-vs-bf16'):
        r = {p.name[:-len(f'-{kind}.json')]: json.loads(p.read_text(encoding='utf-8'))
             for p in sorted((ROOT / 'results' / 'validation' / ANCHORS / PLAIN).glob(f'*-{kind}.json'))}
        yield f'{kind}: correlation of the distances ({len(r)} models)', span([x['distance_A']['spearman'] for x in r.values()])
        yield f'{kind}: mean change of q', ', '.join(f"{NAME[k]} {x['abs_dq']['mean']:.4f}" for k, x in r.items())
        yield f'{kind}: largest change of q', num(max(x['abs_dq']['max'] for x in r.values()))
        yield f'{kind}: mean change of a distance', ', '.join(f"{NAME[k]} {x['distance_A']['abs_difference']['mean']:.4f}" for k, x in r.items())
    folders = [f'{c}/{s}' for c in (ANCHORS, OOD, 'controlled-edits') for s in (PLAIN, RISK)]
    for f in folders:
        m = [x for v in checks.label_probability(f).values() for x in v]
        yield f'{f}: percentage of prompts with a total label probability of at least 0.9, below 0.5', (
            f"at least {100 * (1 - max(x['fraction_below_0_9'] for x in m)):.1f}, at most {100 * max(x['fraction_below_0_5'] for x in m):.1f}")
    for s in (PLAIN, RISK):
        prompted = [checks.label_mass(p) for p in character_exports(f'oct-personas/{s}')[0].values()]
        yield f'oct-personas/{s}: base models, percentage with at least 0.9', f"at least {100 * (1 - max(x['fraction_below_0_9'] for x in prompted)):.1f}"


NUMBERS = (example, edits, edit_checks, wording, title, agreement_of_models, hidden, maps, judge, judge_checks, trained, trained_checks, tags, validation)


def main():
    for part in NUMBERS:
        for name, value in part():
            print(f'{name}: {value}')


if __name__ == '__main__':
    main()
