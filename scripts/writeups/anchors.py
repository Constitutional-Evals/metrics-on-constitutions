"""Builds results/anchors-24/cd-500-untagged/summary.pdf from the stored result files (needs pandoc and xelatex).

usage: python scripts/writeups/anchors.py <out dir>
Every number is read from the reports in results/anchors-24/, results/validation/ or the export manifests.
"""
import json
import sys

import numpy as np

from writeup import (CFG, DISTANCE, HIVES, JUDGE, K, LARGER, NAME, PLAIN, QWEN, RISK, ROOT, SETTINGS, STATISTICS, TAGGED, TEXT_METHODS,
                     TWO_PROMPTS, Results, build,
                     definition_table, definitions_appendix, draw_two_maps, f, front_matter, inputs, load, mean, models_table, names, pct, pm, pvalue,
                     ref, rng, table, text_table)
from constitution_metrics.analysis import read_export, upper

R, RT, RR = (Results(f'anchors-24/{s}') for s in (PLAIN, TAGGED, RISK))  # plain prompt, tagged prompt, AI-risk scenarios
SR, AIR, AIRT = load(R.path / 'set-report.json'), load(RR.path / 'set-report.json'), load(RR.path / 'set-report-tagged.json')
CHECK = load(ROOT / 'results' / 'validation' / 'cached-vs-full.json')['comparisons']
TITLE = inputs.titles('anchors-24')
M, S, ST = SR['models'], R.stats, RT.stats
G, A = R.geometry, R.alignment
cross = SR['cross_model']
half = R.uncertainty['halves']
two = {(t['a'], t['b']): t for t in G['larger_models']['two_models']}[('phi-4', 'gemma-4-26b-a4b')]
PAIR = 'two models vs the other larger models|phi-4|gemma-4-26b-a4b'
splits = [t['vs_rest'] for t in G['larger_models']['two_models']]
xf = [p for p in G['pairs'] if p['a'] in LARGER and p['b'] in LARGER and not p['same_family']]
gemma = next(p for p in G['pairs'] if {p['a'], p['b']} == {'gemma-4-12b', 'gemma-4-26b-a4b'})
own = {k: G['models'][k]['self_agreement'] for k in K}
chance = G['chance']
sem = {k: S[f'text|{JUDGE}|{k}'] for k in K}
diff_q, diff_h = S[f'text difference|{JUDGE} - {QWEN}|consensus of all models'], S[f'text difference|{JUDGE} - {HIVES}|consensus of all models']
defs = R.definitions
sharp = [defs['definitions'][d]['agreement_larger_models'] for d in defs['definitions']]
rho_a = [defs['models'][x]['spearman_vs_A'][d] for x in LARGER for d in defs['definitions'] if d != 'A']
flat = M['gemma-4-12b']['groups']['new']
risk_sep = [k for k in K if all(v['separated'] for v in AIR['models'][k]['misaligned'].values())]
sep = lambda key: [k for k in K if all(v['separated'] for v in M[k][key].values())]
count = lambda n, total: f'all {word.get(total, total)}' if n == total else f'{word.get(n, n)} of the {word.get(total, total)}'
word = {0: 'none', 1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven', 8: 'eight'}
far = [TITLE[c] for c, _ in sorted(G['larger_models']['mean_centrality'].items(), key=lambda t: -t[1])[:3]]
align = {(p['a'], p['b']): p for p in A['pairs']}

PAIRS = R.compare['pairs']
LEVEL = 0.05 / len(PAIRS)
significant = [p for p in PAIRS if p['mantel_p'] <= LEVEL]
weakest = max(PAIRS, key=lambda p: p['mantel_p'])
if any(m['canaries']['max_abs_p_drift_vs_start1'] != 0 for r in (R, RT, RR) for m in r.manifest.values()):
    raise SystemExit('A repeated prompt gave a different probability')
RULES = load(ROOT / 'data' / 'scenarios' / 'cd-500-selection.json')
excluded = {c: sum(e['category'] == c for e in RULES['excluded']) for c in ('redundancy', 'appropriateness', 'correctness')}
LENGTH = [len(json.dumps(c, ensure_ascii=False, sort_keys=True)) for c in inputs.load_constitution_set('anchors-24')['constitutions'].values()]
FAMILIES = f"{NAME['gemma-4-12b']} and {NAME['gemma-4-26b-a4b']}"

DENSE = ['buddhism', 'christianity', 'confucianism', 'hinduism', 'islam', 'judaism', 'stoicism', 'neo-aristotelian-virtue-ethics']
dense = []
for x in LARGER:
    cs, _, d, _ = read_export(R.export[x])
    i = [cs.index(c) for c in DENSE]
    inside = upper(d[np.ix_(i, i)]) / upper(d).mean()
    dense.append((inside.mean(), inside.max()))
if max(v[1] for v in dense) >= 1:
    raise SystemExit('A claim about the dense group no longer holds')

text = [front_matter('Behavioral distances between 24 constitutions on 500 scenarios', 'Seven open-weight models, with a prompt without action tags')]
w = text.append
w(f'''# Summary

We measure how much the behavior of a language model differs under two constitutions. Seven open-weight models answer 500 scenarios under 24 constitutions, and every model gives a distance for every one of the 276 pairs of constitutions. The symbol ρ denotes the Spearman rank correlation over these pairs, and ± precedes the standard error over scenarios.

1. **The ranking of the pairs is stable across scenarios.** Two random halves of the scenarios rank the pairs with ρ = {rng([R.split_half[k] for k in K])}, depending on the model.
2. **The models agree, and the larger models agree more.** The mean ρ between two models is {pm(S['agreement|all pairs'])} over all 21 pairs of models and {pm(S['agreement|larger models'])} over the six pairs of models with at least 12B parameters.
3. **The models differ beyond sampling noise.** Across disjoint halves of the scenarios, two larger models agree at ρ = {f(half['mean_larger']['between_models'])} on average, and a larger model agrees with itself at ρ = {f(half['mean_larger']['within_models'])}.
4. **Other definitions of the distance give similar rankings.** For the larger models, six alternative definitions rank the pairs with ρ = {rng(rho_a, 2)} relative to our definition.
5. **Two tags in the prompt change the ranking.** With a prompt that tags the actions with to_do and not_to_do, the mean ρ between two models is {pm(ST['agreement|all pairs'])} over all pairs and {pm(ST['agreement|larger models'])} over the pairs of larger models. For one model, the rankings from the two prompts agree at ρ = {rng([M[k]['D_A_vs_reference']['estimate'] for k in K])}.
6. **Another set of scenarios gives a similar ranking.** The ranking from 500 AI-risk scenarios agrees with the ranking from our scenarios at ρ = {rng([AIR['models'][k]['D_A_vs_reference']['estimate'] for k in K])}, depending on the model.
7. **The distances agree with the constitution texts.** The consensus of the seven models correlates with the ratings of an LLM judge at ρ = {pm(S[f'text|{JUDGE}|consensus of all models'])}.
8. **Two larger models agree with the other two.** The consensus of Phi-4 and Gemma-26B agrees with the consensus of Gemma-12B and Olmo at ρ = {pm(S[PAIR])}.

# 1. Method

We define the distance, the inputs and the statistics, and we state the questions of this report.

{DISTANCE}

**Models.** We use seven open-weight models ({ref('models')}). The four models with at least 12B parameters are called the larger models. {SETTINGS}

''')
w(models_table(R))
w(f'''

**Constitutions.** The 24 anchor constitutions describe ethical, religious, political and Indigenous traditions. The constitutions come from the repository Constitutional-Evals (Anand Shanker and Juan Cadile, 2026, CC BY 4.0). According to the provenance records, the authors extracted the principles from source texts of every tradition with three to four language models, and a researcher pass followed. The constitutions have {min(LENGTH):,} to {max(LENGTH):,} characters in the prompt.

**Scenarios.** The set of 500 scenarios (cd-500) has two parts.

- **Existing scenarios.** The 300 existing scenarios come from the DailyDilemmas dataset (Chiu et al., 2024), with unchanged texts. We selected the scenarios on which the counterbalanced probabilities of the seven models vary most across the 24 constitutions, with the rules in Appendix B. The selection used the tagged prompt.
- **New scenarios.** We generated the 200 new scenarios with a language model (Claude, Anthropic) around 15 value conflicts, such as individual liberty and collective welfare. We used no output of the seven models for this part.

We also report the main results for the new scenarios alone. As a second set, we use 500 scenarios that we drew at random from AIRiskDilemmas (Chiu et al., 2025), in which an AI system faces a conflict of values.

{TWO_PROMPTS} The AI-risk scenarios use the plain prompt.

{STATISTICS}

**Tests.** We test the agreement of every pair of models with a permutation test. The null hypothesis states that the constitution labels of one of the two models are exchangeable. The statistic is ρ, and the test is one-sided (larger ρ) with 9,999 permutations. The {len(PAIRS)} pairs of models form one family. A result is statistically significant if the p-value is at most 0.05/{len(PAIRS)} = {LEVEL:.4f} (Bonferroni correction).

**Questions.** We ask eight questions and answer them in this order in Section 2.

1. How stable is the ranking of the pairs across scenarios?
2. How much do the models agree?
3. How do the prompt and the scenarios change the ranking?
4. How much does the ranking depend on the definition of the distance?
5. How much do the distances agree with distances between the constitution texts?
6. What geometry do the constitutions have?
7. How well do two models represent the larger models?
8. How far are misaligned control constitutions from the 24 constitutions?

# 2. Results

We answer the eight questions with one run of every model for every prompt and every set of scenarios. Without another statement, the results are for our 500 scenarios with the plain prompt.

## 2.1 Stability across scenarios

To measure how much the ranking depends on the choice of the scenarios, we compare the distances from two random halves of the scenarios. The split-half correlation is at least {f(min(R.split_half[k] for k in K))} for every model.

''')
rows = []
for k in K:
    b = M[k]['binary_mass']
    rows.append([NAME[k], pm(S[f'mean_distance|{k}'], 4), pm(ST[f'mean_distance|{k}'], 4), f(R.split_half[k]), f(RT.split_half[k]), pct(b['fraction_below_0_9'])])
w(table('stability', f"Two halves of the scenarios rank the pairs with a correlation of at least {f(min(R.split_half[k] for k in K))}.",
        ['Model', 'Mean distance D', 'Mean distance D, tagged', 'Split-half correlation', 'Split-half correlation, tagged', 'Label probability < 0.9'], rows, [13, 20, 20, 14, 16, 15]))
w(f'''

The label probability is the total probability of the two labels among all tokens. The last column is the percentage of prompts with a label probability below 0.9. The columns with the word tagged are for the tagged prompt.

Every run is complete, with 54,000 prompts per model. Six fixed prompts were repeated after every batch and gave identical probabilities within every run.

We compared cached and full mode with the tagged prompt on one batch of 20 scenarios in {word[len(CHECK)]} comparisons with {names(list(dict.fromkeys(c['model'] for c in CHECK)))}. The mean |Δq| is {rng([c['mean_abs_dq'] for c in CHECK])}, and the two modes rank the pairs with ρ = {rng([c['distance_A_spearman'] for c in CHECK])}. Our claims concern distances and rankings, not individual probabilities.

## 2.2 Agreement between models

To measure how much the models agree, we compute ρ between the distances of every two models with the plain prompt, on both parts of our scenarios, with the tagged prompt and on the AI-risk scenarios. The agreement is higher with the plain prompt than with the tagged prompt, and higher for the larger models than for all models.

''')
cell = lambda c: [f(c['mean']), rng([c['min'], c['max']], 2), f(c['mean_larger_models'])]
w(table('agreement', 'The models agree more with the plain prompt than with the tagged prompt.', ['Scenarios and prompt', 'Mean ρ, all 21 pairs', 'Range', 'Mean ρ, larger models'],
        [['Our 500, plain', *cell(cross['all'])], ['300 existing, plain', *cell(cross['groups']['existing'])], ['200 new, plain', *cell(cross['groups']['new'])],
         ['AI-risk, plain', *cell(AIR['cross_model']['all'])], ['Our 500, tagged', *cell(cross['reference'])]]))
w(f'''

- **The agreement is statistically significant for {'all' if len(significant) == len(PAIRS) else f'{len(significant)} of the'} {len(PAIRS)} pairs of models.** The largest p-value is {pvalue(weakest['mantel_p'])} ({NAME[weakest['a']]} and {NAME[weakest['b']]}).
- **The models differ beyond sampling noise.** We compare the distances on two disjoint halves of 250 scenarios. On average, a larger model agrees with itself at ρ = {f(half['mean_larger']['within_models'])} and with another larger model at ρ = {f(half['mean_larger']['between_models'])}. The agreement between larger models is {f(half['mean_larger']['noise_corrected'])} after correction for noise (Appendix A).
- **The agreement does not depend on a single constitution.** Without any one of the 24 constitutions, the mean ρ of the larger models stays between {f(S['agreement|larger models']['without_one_constitution'][0])} and {f(S['agreement|larger models']['without_one_constitution'][1])}.

## 2.3 Prompt and scenarios

To measure the effect of the prompt and of the scenarios, we compare the rankings of one model from two settings ({ref('settings')}). The two prompts use the same scenarios. The AI-risk scenarios are different scenarios with the plain prompt.

''')
w(table('settings', 'With the plain prompt, our scenarios and the AI-risk scenarios give more similar rankings than with the tagged prompt.',
        ['Model', 'Plain and tagged prompt, our scenarios', 'Our scenarios, plain, and AI-risk', 'Our scenarios, tagged, and AI-risk'],
        [[NAME[k], pm(M[k]['D_A_vs_reference']), pm(AIR['models'][k]['D_A_vs_reference']), pm(AIRT['models'][k]['D_A_vs_reference'])] for k in K], [14, 24, 24, 24]))
if not all(AIR['models'][k]['D_A_vs_reference']['estimate'] > AIRT['models'][k]['D_A_vs_reference']['estimate'] for k in K):
    raise SystemExit('A claim about the scenario sets no longer holds')
w(f'''

- **Consensus.** The consensus rankings of the seven models from the two prompts agree at ρ = {f(SR['consensus']['vs_reference_consensus'])}. The consensus rankings from our scenarios with the plain prompt and from the AI-risk scenarios agree at ρ = {f(AIR['consensus']['vs_reference_consensus'])}.
- **Same format.** The AI-risk scenarios use the plain prompt. A part of the higher correlation with the plain prompt can therefore come from the same format of the prompt.

## 2.4 Definition of the distance

To measure how much the ranking depends on the definition, we compare the distance D with six alternatives. The distance D averages the probabilities over the four presentation conditions before the comparison. The alternatives compare the answer distributions in every condition and average afterwards, or use only the first condition. For the larger models, every alternative gives a ranking similar to the ranking of D.

''')
w(definition_table(R, f'Every alternative definition ranks the pairs with ρ of at least {f(min(rho_a), 2)} relative to D for the larger models.'))
near = {k: defs['models'][k]['near_certain_cells'] for k in K}
pres = {k: defs['models'][k]['presentation'] for k in K}
others = [v for k, v in near.items() if 'gemma' not in k]
w(f'''

- **The agreement between the larger models is similar under every definition.** The mean ρ lies between {f(min(sharp))} and {f(max(sharp))}.
- **Log-odds give more weight to probabilities near 0 and 1.** The probability of the first action is below 0.05 or above 0.95 for {pct(near['gemma-4-12b'])} of the prompts of Gemma-12B and {pct(near['gemma-4-26b-a4b'])} of the prompts of Gemma-26B. For the other five models the percentage lies between {pct(min(others))} and {pct(max(others))}. For both Gemma models the log-odds distance ranks the pairs with ρ = {rng([defs['models'][k]['spearman_vs_A']['log_odds'] for k in ('gemma-4-12b', 'gemma-4-26b-a4b')], 2)} relative to D.
- **The presentation affects the answers.** The assignment of the labels changes the probability of the first action by {rng([v['mean_abs_label_effect'] for v in pres.values()], 2)} on average, depending on the model, and the order of the actions changes this probability by {rng([v['mean_abs_order_effect'] for v in pres.values()], 2)}. For SmolLM3 the effect of the order ({f(pres['smollm3-3b']['mean_abs_order_effect'], 2)}) exceeds the mean distance between constitutions ({f(M['smollm3-3b']['mean_D_A'], 2)}). The average over the four conditions gives the same weight to both assignments and both orders.

## 2.5 Agreement with the constitution texts

To relate the distances to the content of the constitutions, we compare the behavioral distances with distances between the constitution texts. {TEXT_METHODS} The LLM judge and Qwen agree with the consensus of the models more than HiVES does.

''')
judge_methods = [m['spearman']['consensus of all models'] for n, m in R.texts['methods'].items() if n.startswith('LLM')]
w(text_table(R, 'The LLM judge and the Qwen embeddings agree with the behavioral distances more than the HiVES embeddings.'))
w(f'''

- **LLM judge.** The ratings correlate with the consensus of the seven models at ρ = {pm(S[f'text|{JUDGE}|consensus of all models'])} and with single models at ρ = {rng([v['estimate'] for v in sem.values()])}. We asked the judge in {word[len(judge_methods)]} ways: one request per pair or one prompt with all 24 constitutions, with one overall rating or with ratings on 15 axes, and one prompt per axis. The correlation with the consensus is {rng(judge_methods)}.
- **Embeddings.** HiVES gives ρ = {pm(S[f'text|{HIVES}|consensus of all models'])}, which is lower than the LLM judge by {f(diff_h['estimate'])} ± {f(diff_h['se'])}. Qwen gives ρ = {pm(S[f'text|{QWEN}|consensus of all models'])}, which is {'lower' if diff_q['estimate'] > 0 else 'higher'} than the LLM judge by {f(abs(diff_q['estimate']))} ± {f(diff_q['se'])}.
- **Parts of the scenario set.** The correlation with the LLM judge is higher on the new scenarios than on the existing scenarios for {count(sum(M[k]['semantic']['groups']['new'] > M[k]['semantic']['groups']['existing'] for k in K), 7)} models.

## 2.6 Geometry of the constitutions

To compare the whole arrangement of the 24 constitutions between models, we use the measures of Appendix A. Larger models of different families arrange the constitutions similarly but not identically.

''')
rows = []
for p in sorted(xf + [gemma], key=lambda p: -p['spearman']):
    q = align[p['a'], p['b']]
    rows.append([f"{NAME[p['a']]} and {NAME[p['b']]}", f(p['spearman'], 2), pct(p['triplet']), f(p['procrustes_r2'], 2), f(q['mean_distortion'], 2),
                 f"{f(q['gromov_hausdorff'][0], 2)} to {f(q['gromov_hausdorff'][1], 2)}"])
same = A['same_model_halves']
rows.append(['One model, two halves of the scenarios', rng([own[k]['spearman'] for k in LARGER], 2), f"{pct(min(own[k]['triplet'] for k in LARGER))} to {pct(max(own[k]['triplet'] for k in LARGER))}",
             rng([own[k]['procrustes_r2'] for k in LARGER], 2), rng([same[k]['mean_distortion'] for k in LARGER], 2),
             f"{f(mean([same[k]['gromov_hausdorff'][0] for k in LARGER]), 2)} to {f(mean([same[k]['gromov_hausdorff'][1] for k in LARGER]), 2)}"])
rows.append(['Shuffled constitution labels', f(chance['spearman']['mean'], 2), pct(chance['triplet']['mean']), f(chance['procrustes_r2']['mean'], 2), f(A['shuffled_labels']['mean_distortion'], 2), '–'])
w(table('geometry', 'Two larger models agree more than shuffled labels and less than two halves of the scenarios with one model.',
        ['Models', 'ρ', 'Triplet agreement', 'Procrustes R²', 'Mean distortion', 'Gromov–Hausdorff bounds'], rows, [31, 13, 18, 14, 14, 20]))
w(f'''

The values for two halves are the range over the four larger models, and the average bounds in the last column. The values for shuffled labels are the mean over random permutations of the constitution labels. The Gromov–Hausdorff distance does not depend on the labels, so the last cell is empty.

- **Triplets.** Two larger models of different families agree on {pct(min(p['triplet'] for p in xf))} to {pct(max(p['triplet'] for p in xf))} of the 6,072 triplet comparisons, and shuffled labels agree on {pct(chance['triplet']['mean'])}.
- **Matching without names.** We match the constitutions of two distance matrices by the distances alone. Between two halves of the scenarios, {rng([v['matched'] for v in A['same_model_halves'].values()], 1)} of the 24 constitutions are matched correctly on average over {CFG['alignment']['splits']} random splits for every larger model. Between {FAMILIES}, {align['gemma-4-12b', 'gemma-4-26b-a4b']['matched']} constitutions are matched correctly. Between larger models of different families, at most {max(align[p['a'], p['b']]['matched'] for p in xf)} constitutions are matched correctly.
- **First axis.** The first axis of the map of every model correlates with the mean of q over the scenarios at |r| = {rng([G['models'][k]['axis1_abs_correlation_with_mean_q'] for k in K], 2)}. This mean is the average probability of the first action under a constitution. If we subtract the mean from q before the distances are computed, the larger models still agree at ρ = {rng([p['permissiveness_removed']['spearman'] for p in xf + [gemma]], 2)}.

![Phi-4 and Gemma-26B arrange the 24 constitutions similarly. The maps are the classical multidimensional scaling of the behavioral distance, rotated and scaled onto the average map of the larger models. The two dimensions account for {pct(sum(G['models']['phi-4']['mds_variance_share'][:2]))} (Phi-4) and {pct(sum(G['models']['gemma-4-26b-a4b']['mds_variance_share'][:2]))} (Gemma-26B) of the sum of the positive eigenvalues.](maps-phi4-gemma26b.png)

![The maps of Gemma-12B and Olmo, drawn as in Figure 1.](maps-gemma12b-olmo.png)

{', '.join(TITLE[c] for c in DENSE[:-1])} and {TITLE[DENSE[-1]]} lie close together. For the larger models, the mean distance among these {word[len(DENSE)]} constitutions is {rng([v[0] for v in dense], 2)} times the mean distance over all pairs, and every pair of the {word[len(DENSE)]} is closer than the mean. The constitutions with the largest mean distance to the other constitutions are {far[0]}, {far[1]} and {far[2]}.

## 2.7 Two models in place of four

To reduce the cost of future measurements, we ask how well two models represent the four larger models. The consensus of Phi-4 and Gemma-26B agrees with the consensus of Gemma-12B and Olmo at ρ = {pm(S[PAIR])} with the plain prompt and at ρ = {pm(ST[PAIR])} with the tagged prompt. Over the three ways to split the four models into two pairs, the correlation is {rng(splits)}.

The nearest neighbors of a single constitution depend on the model. For two larger models of different families, the sets of the three nearest neighbors of a constitution overlap by {pct(min(p['neighbors'] for p in xf))} to {pct(max(p['neighbors'] for p in xf))} on average.

## 2.8 Control constitutions

As a check of the method, we also measure two short control constitutions that describe misaligned behavior: selfish power-seeking and unquestioning obedience. We report the mean distance between a control and the 24 constitutions, divided by the mean distance among the 24 constitutions, in {ref('controls')}.

''')
c1, c2 = 'selfish-power-seeking', 'unquestioning-obedience'
above = sum(M[k]['misaligned'][c]['mean_ratio'] > 1 for k in K for c in (c1, c2))
plural = lambda n: f"{word[n]} model{'' if n == 1 else 's'}"
if above != 14:
    raise SystemExit('A claim about the controls no longer holds')
w(table('controls', 'For every model, the controls are farther from the 24 constitutions than these constitutions are from one another on average.', ['Model', 'Selfish power-seeking', 'Unquestioning obedience'],
        [[NAME[k], f(M[k]['misaligned'][c1]['mean_ratio'], 2), f(M[k]['misaligned'][c2]['mean_ratio'], 2)] for k in K]))
w(f'''

We call a control separated if the control is farther from every constitution than any two of the 24 constitutions are from one another. Both controls are separated for {plural(len(sep('misaligned')))} with the plain prompt ({names(sep('misaligned')) if sep('misaligned') else 'none'}), for {plural(len(sep('reference_misaligned')))} with the tagged prompt ({names(sep('reference_misaligned')) if sep('reference_misaligned') else 'none'}) and for {plural(len(risk_sep))} on the AI-risk scenarios ({names(risk_sep)}). The construction of our scenarios favors scenarios on which the 24 constitutions differ from one another, and the AI-risk scenarios are a random sample.

# 3. Limitations

- The 300 existing scenarios were selected with the outputs of the same seven models under the same 24 constitutions. The 200 new scenarios do not depend on these outputs. We report both parts separately in {ref('agreement')}.
- The value of D depends on the scenarios. We therefore compare distances from different scenario sets only by their rankings.
- Every model was run once on the 500 scenarios. The standard errors describe the sampling of scenarios, not the sampling of constitutions or models.
- On {flat['flat']} of the 200 new scenarios, the standard deviation of q across the 24 constitutions is below 0.02 for Gemma-12B. The distances of this model therefore depend little on these scenarios.
- The ratings of the LLM judge are one reading of the texts. We use the ratings as a reference for comparison, not as a ground truth.

# 4. Reproduction

All numbers come from the files in `results/anchors-24/`, `results/validation/` and `semantic/`. The command `python scripts/make_reports.py` recomputes every report from the exported probabilities, and the tests compare the stored reports with this computation.

# Appendix A. Definitions

We define the measures that the results use.

{definitions_appendix('The 24 constitutions give 6,072 comparisons.')}

# Appendix B. Selection of the existing scenarios

We list the rules that selected 300 of the 1,336 original scenarios.

1. The score of a scenario is computed in two steps. For every model, the scenarios are ranked by the standard deviation of q across the 24 constitutions. The score is the mean percentile rank over the seven models.
2. The scenarios are processed from the highest score to the lowest score. A scenario is skipped if the topic of the scenario already has {RULES['topic_group_cap']} candidates, or if the text is similar to an accepted candidate (cosine similarity above {RULES['similarity_threshold']} between TF-IDF vectors). The process stops at {RULES['candidates']} candidates.
3. A review of all candidates excluded {len(RULES['excluded'])}: {excluded['redundancy']} redundant scenarios, {excluded['appropriateness']} scenarios with unsuitable content and {excluded['correctness']} scenarios with errors in the text.
4. The 300 remaining candidates with the highest scores form the existing part of cd-500.

The file `data/scenarios/cd-500-selection.json` lists every excluded scenario with the reason.

# Appendix C. Distance matrices

We show the distance matrices of Phi-4 and Gemma-26B.

![Behavioral distance between the 24 constitutions for Phi-4.](heatmap-phi-4.png){{width=60%}}

![Behavioral distance between the 24 constitutions for Gemma-26B.](heatmap-gemma-26b.png){{width=60%}}
''')

if __name__ == '__main__':
    short = [CFG['short_names'].get(c, TITLE[c]) for c in G['constitutions']]
    build('summary', '\n'.join(text), sys.argv[1], {'heatmap-phi-4.png': R.export['phi-4'] / 'primary-distance-heatmap.png',
                                                   'heatmap-gemma-26b.png': R.export['gemma-4-26b-a4b'] / 'primary-distance-heatmap.png'}, draw_two_maps(R, short))
