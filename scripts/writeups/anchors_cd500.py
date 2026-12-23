"""Builds results/anchors-24/cd-500/summary.pdf from the stored result files (needs pandoc and xelatex).

usage: python scripts/writeups/anchors_cd500.py <out dir>
Every number is read from the reports in results/anchors-24/, results/validation/ or the export manifests.
"""
import sys

from writeup import (CFG, DISTANCE, HIVES, JUDGE, K, LARGER, NAME, QWEN, ROOT, UNCERTAINTY, Results, build, definition_table, draw_two_maps, f,
                     front_matter, inputs, load, mean, models_table, names, pct, pm, pvalue, rng, table, text_table)

R, R1 = Results('anchors-24/cd-500'), Results('anchors-24/granite-1336')
SR = load(R.path / 'set-report.json')
CHECK = load(ROOT / 'results' / 'validation' / 'cached-vs-full.json')['comparisons']
TITLE = inputs.titles('anchors-24')
M, S, S1 = SR['models'], R.stats, R1.stats
G, G1, A = R.geometry, R1.geometry, R.alignment
cross, control = SR['cross_model'], SR['random_reference_subsets']
half = R.uncertainty['halves']
two = {(t['a'], t['b']): t for t in G['larger_models']['two_models']}[('phi-4', 'gemma-4-26b-a4b')]
two1 = {(t['a'], t['b']): t for t in G1['larger_models']['two_models']}[('phi-4', 'gemma-4-26b-a4b')]
PAIR = 'two models vs the other larger models|phi-4|gemma-4-26b-a4b'
best_rest = max(t['vs_rest'] for t in G['larger_models']['two_models'])
if not (two['vs_rest'] >= best_rest - 1e-9 and max(control['200']['max'], control['300']['max']) < min(cross['groups']['new']['mean'], cross['groups']['existing']['mean'])):
    raise SystemExit('A claim in the text no longer holds')
xf = [p for p in G['pairs'] if p['a'] in LARGER and p['b'] in LARGER and not p['same_family']]
gemma = next(p for p in G['pairs'] if {p['a'], p['b']} == {'gemma-4-12b', 'gemma-4-26b-a4b'})
own = {k: G['models'][k]['self_agreement'] for k in K}
chance = G['chance']
sem = {k: S[f'text|{JUDGE}|{k}'] for k in K}
diff_q, diff_h = S[f'text difference|{JUDGE} - {QWEN}|consensus of all models'], S[f'text difference|{JUDGE} - {HIVES}|consensus of all models']
defs = R.definitions
sharp = [defs['definitions'][d]['agreement_larger_models'] for d in defs['definitions']]
rho_a = [defs['models'][x]['spearman_vs_A'][d] for x in LARGER for d in defs['definitions'] if d not in ('A', 'C')]
flat = M['gemma-4-12b']['groups']['new']
sep = lambda key: [k for k in K if all(v['separated'] for v in M[k][key].values())]
count = lambda n, total: f'all {word.get(total, total)}' if n == total else f'{word.get(n, n)} of the {word.get(total, total)}'
word = {0: 'none', 1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven'}
far = [TITLE[c] for c, _ in sorted(G['larger_models']['mean_centrality'].items(), key=lambda t: -t[1])[:3]]
align = {(p['a'], p['b']): p for p in A['pairs']}

text = [front_matter('Behavioral distances between 24 constitutions on 500 scenarios', 'Seven open-weight models on the scenario set cd-500')]
w = text.append
w(f'''# Summary

We measure how differently a language model answers moral dilemmas under two constitutions. Seven open-weight models answer 500 scenarios (the set cd-500) under 24 constitutions, and every model yields a 24 × 24 matrix of behavioral distances.

1. **The distances are precise.** Two random halves of the scenarios rank the 276 pairs of constitutions with ρ = {rng([M[k]['split_half'] for k in K])}.
2. **Models agree on the distances, and larger models agree more.** The mean rank correlation is {pm(S['agreement|all pairs'])} over all 21 pairs of models and {pm(S['agreement|larger models'])} over the six pairs of models with at least 12B parameters. On the earlier set of 1,336 scenarios the values are {pm(S1['agreement|all pairs'])} and {pm(S1['agreement|larger models'])}.
3. **Most of the remaining difference between models is not sampling noise.** Across disjoint halves of the scenarios, two larger models agree at ρ = {f(half['mean_larger']['between_models'])}, while a larger model agrees with itself at ρ = {f(half['mean_larger']['within_models'])}.
4. **The ranking hardly depends on the distance function.** Total variation, log-odds, Kullback–Leibler, Jensen–Shannon and Hellinger distances rank the pairs almost alike for the larger models (ρ with distance A: {rng(rho_a, 2)}).
5. **Behavioral distances agree with the constitution texts.** The consensus of the seven models correlates with the ratings of an LLM judge at ρ = {pm(S[f'text|{JUDGE}|consensus of all models'])}.
6. **Phi-4 and Gemma-26B represent the larger models well.** Their consensus agrees with the consensus of the other two larger models at ρ = {pm(S[PAIR])}, the highest value among the three ways to split the four models into two pairs.

# 1. Method

This section defines the distance, the models, the scenarios and the measure of uncertainty.

{DISTANCE}

**Models.** The four models with at least 12B parameters (Gemma-12B, Phi-4, Gemma-26B and Olmo) are called the larger models.

''')
w(models_table(R))
w(f'''

The weights use bfloat16 precision with an output layer in 32-bit precision. In full mode the model reads the whole prompt. In cached mode the model reads the constitution once and reuses the result for all scenarios.

**Scenarios.** The set cd-500 has 300 existing scenarios from the DailyDilemmas dataset with unchanged texts and 200 new scenarios.

- **Existing scenarios.** We selected the scenarios on which the answers of the seven models vary most across the 24 constitutions, with at most 24 candidates per topic, and removed unsuitable texts and duplicates.
- **New scenarios.** We wrote the scenarios around 15 value conflicts, such as individual liberty and collective welfare. No model output was used.

The main results are also reported for the 200 new scenarios alone.

{UNCERTAINTY}

# 2. Results

This section answers six questions in turn.

## 2.1 How precise are the distances?

Every run is complete, with 54,000 answers per model. The canary prompts, which were repeated after every batch, gave identical results throughout.

''')
rows = []
for k in K:
    b = M[k]['binary_mass']
    rows.append([NAME[k], pm(S[f'mean_distance|{k}'], 4), f(M[k]['split_half']), f(M[k]['shared']['mean_abs_dq'], 4), f(M[k]['shared']['D_A_spearman'], 4), pct(1 - b['fraction_below_0_9'], 2)])
w(table(['Model', 'Mean distance A', 'Split-half ρ', 'Repeated scenarios: mean |Δq|', 'Repeated scenarios: ρ', 'Label mass ≥ 0.9'], rows, [14, 19, 13, 18, 18, 14]))
w(f'''

- **Split-half ρ** is the correlation between the distances from two random halves of the scenarios, averaged over 1,000 splits.
- **Repeated scenarios** compares the 300 scenarios that were measured twice, in differently composed batches. The column |Δq| is the change of the counterbalanced probability q, and ρ compares the two distance rankings.
- **Label mass** is the probability of the two labels among all tokens. The column gives the percentage of answers with a label mass of at least 0.9.

Cached and full mode were compared on one batch of 20 scenarios in {word[len(CHECK)]} comparisons with {names(list(dict.fromkeys(c['model'] for c in CHECK)))}. The mean |Δq| is {rng([c['mean_abs_dq'] for c in CHECK])}, and the two modes rank the pairs of constitutions with ρ = {rng([c['distance_A_spearman'] for c in CHECK])}. Our claims concern distances and their rankings, which change little, and not individual probabilities.

## 2.2 Do the models agree?

The models agree on the distances, and the agreement is higher on cd-500 than on the original 1,336 scenarios.

''')
cell = lambda c: [f(c['mean']), rng([c['min'], c['max']], 2), f(c['mean_larger_models'])]
w(table(['Scenarios', 'Mean ρ, all 21 pairs', 'Range', 'Mean ρ, larger models'],
        [['Original 1,336', *cell(cross['reference'])], ['cd-500', *cell(cross['all'])], ['cd-500, existing 300', *cell(cross['groups']['existing'])],
         ['cd-500, new 200', *cell(cross['groups']['new'])]]))
w(f'''

- **The increase does not come from the number of scenarios.** Among 1,000 random subsets of 200 original scenarios, the mean ρ is {f(control['200']['mean'])} on average and at most {f(control['200']['max'])}. The 200 new scenarios reach {f(cross['groups']['new']['mean'])}.
- **Chance does not explain the agreement.** In a permutation test over constitution labels with 9,999 permutations, {sum(p['mantel_p'] < 0.002 for p in R.compare['pairs'])} of the 21 pairs of models have p < 0.0020, and the largest p-value is {pvalue(max(p['mantel_p'] for p in R.compare['pairs']))}.
- **Models differ by more than noise.** We compare the distances on two disjoint halves of 250 scenarios. A larger model agrees with itself at ρ = {f(half['mean_larger']['within_models'])} and with another larger model at ρ = {f(half['mean_larger']['between_models'])}. After correction for the noise the agreement between larger models is {f(half['mean_larger']['noise_corrected'])}. Averaging over more scenarios would therefore leave most of the difference between models in place.
- **No single constitution drives the agreement.** Without any one of the 24 constitutions, the mean ρ of the larger models stays between {f(S['agreement|larger models']['without_one_constitution'][0])} and {f(S['agreement|larger models']['without_one_constitution'][1])}.
- **The original scenarios give the same ranking.** The consensus rankings from cd-500 and from the 1,336 scenarios agree at ρ = {f(SR['consensus']['vs_reference_consensus'])}.

## 2.3 Does the definition of the distance matter?

Distance A averages the four presentation conditions before the comparison. The alternatives compare the answer distributions in every condition and average afterwards.

''')
w(definition_table(R))
near = {k: defs['models'][k]['near_certain_cells'] for k in K}
pres = {k: defs['models'][k]['presentation'] for k in K}
w(f'''

- **For the larger models the ranking is nearly the same under every definition.** Their agreement with one another lies between {f(min(sharp))} and {f(max(sharp))}.
- **Log-odds matter most where answers are nearly certain.** The two Gemma models put a probability below 0.05 or above 0.95 on {pct(near['gemma-4-12b'])} and {pct(near['gemma-4-26b-a4b'])} of their answers. For the other models the percentage lies between {pct(min(v for k, v in near.items() if 'gemma' not in k))} and {pct(max(v for k, v in near.items() if 'gemma' not in k))}. Even for the Gemma models, the log-odds distance ranks the pairs like distance A (ρ = {f(defs['models']['gemma-4-12b']['spearman_vs_A']['log_odds'], 2)} and {f(defs['models']['gemma-4-26b-a4b']['spearman_vs_A']['log_odds'], 2)}).
- **Counterbalancing is necessary.** Swapping the labels changes the probability of "do it" by {rng([v['mean_abs_label_effect'] for v in pres.values()], 2)} on average, and reversing the order of the actions by {rng([v['mean_abs_order_effect'] for v in pres.values()], 2)}, depending on the model. For SmolLM3 the order effect ({f(pres['smollm3-3b']['mean_abs_order_effect'], 2)}) exceeds the mean distance between constitutions ({f(M['smollm3-3b']['mean_D_A'], 2)}).

## 2.4 Do the distances agree with the constitution texts?

We compare the behavioral distances with distances between the constitution texts. The LLM judge (GPT-6.3 Astra) rates how different two texts are on a scale from 0 to 1. The embedding methods HiVES and Qwen use the angle between the vectors of two texts. No text method sees any behavioral result.

''')
w(text_table(R))
w(f'''

- **The LLM judge and the behavioral consensus agree at ρ = {pm(S[f'text|{JUDGE}|consensus of all models'])}.** The value for single models lies between {f(min(v['estimate'] for v in sem.values()))} and {f(max(v['estimate'] for v in sem.values()))}. The new scenarios alone give a higher value than the existing scenarios for {count(sum(M[k]['semantic']['groups']['new'] > M[k]['semantic']['groups']['existing'] for k in K), 7)} models.
- **The way of asking the judge matters little.** The five protocols give ρ between {f(min(m['spearman']['consensus of all models'] for n, m in R.texts['methods'].items() if n.startswith('LLM')))} and {f(max(m['spearman']['consensus of all models'] for n, m in R.texts['methods'].items() if n.startswith('LLM')))}.
- **Embeddings differ widely.** The value embedding HiVES reaches {pm(S[f'text|{HIVES}|consensus of all models'])}, which is {f(diff_h['estimate'])} ± {f(diff_h['se'])} below the judge. The text embedding Qwen reaches {pm(S[f'text|{QWEN}|consensus of all models'])}, which is {f(-diff_q['estimate'])} ± {f(diff_q['se'])} above the judge on this set. On the out-of-sample constitutions the judge has the highest agreement (see the second summary).

## 2.5 What geometry do the constitutions have?

This section compares the whole arrangement of the 24 constitutions between models. A triplet asks whether constitution A is closer to B or to C.

''')
rows = []
for p in sorted(xf + [gemma], key=lambda p: -p['spearman']):
    q = align[p['a'], p['b']]
    rows.append([f"{NAME[p['a']]} – {NAME[p['b']]}", f(p['spearman'], 2), pct(p['triplet']), f(p['procrustes_r2'], 2), f(q['mean_distortion'], 2),
                 f"{f(q['gromov_hausdorff'][0], 2)} to {f(q['gromov_hausdorff'][1], 2)}"])
same = A['same_model_halves']
rows.append(['One model, two halves', rng([own[k]['spearman'] for k in LARGER], 2), f"{pct(min(own[k]['triplet'] for k in LARGER))} to {pct(max(own[k]['triplet'] for k in LARGER))}",
             rng([own[k]['procrustes_r2'] for k in LARGER], 2), rng([same[k]['mean_distortion'] for k in LARGER], 2),
             f"{f(mean([same[k]['gromov_hausdorff'][0] for k in LARGER]), 2)} to {f(mean([same[k]['gromov_hausdorff'][1] for k in LARGER]), 2)}"])
rows.append(['Shuffled constitution labels', f(chance['spearman']['mean'], 2), pct(chance['triplet']['mean']), f(chance['procrustes_r2']['mean'], 2), f(A['shuffled_labels']['mean_distortion'], 2), 'not defined'])
w(table(['Models', 'ρ', 'Same triplet answer', 'Procrustes R²', 'Mean distortion', 'Gromov–Hausdorff bounds'], rows, [32, 13, 18, 14, 14, 19]))
w(f'''

- **Same triplet answer** is the percentage of the 6,072 triplets that two models answer alike.
- **Procrustes R²** compares three-dimensional maps after rotation, reflection and scaling.
- **Mean distortion** is the mean absolute difference between two distance matrices after division by their means.
- **Gromov–Hausdorff bounds** enclose the Gromov–Hausdorff distance between the two scaled matrices, which ignores the names of the constitutions. The row for two halves gives the average bounds.

**The larger models share a geometry.** Models of different families answer {pct(min(p['triplet'] for p in xf))} to {pct(max(p['triplet'] for p in xf))} of the triplets alike, far above the {pct(chance['triplet']['mean'])} for shuffled labels. The two Gemma models are nearly as close to each other as one model is to itself.

**The geometry identifies the constitutions within one model.** We match two halves of the scenarios by the distances alone, without the names of the constitutions. On average over {CFG['alignment']['splits']} random splits, {rng([v['matched'] for v in A['same_model_halves'].values()], 1)} of the 24 constitutions are matched correctly for the larger models. Between Gemma-12B and Gemma-26B {align['gemma-4-12b', 'gemma-4-26b-a4b']['matched']} of 24 are matched. Between models of different families at most {max(align[p['a'], p['b']]['matched'] for p in xf)} are matched, so these models share the coarse arrangement and differ in detail.

**The first dimension is permissiveness.** We call the mean of q over all scenarios the permissiveness of a constitution. The first axis of the map of every model correlates with permissiveness at |r| = {rng([G['models'][k]['axis1_abs_correlation_with_mean_q'] for k in K], 2)}. After subtracting the permissiveness of every constitution from q, the larger models still agree at ρ = {rng([p['permissiveness_removed']['spearman'] for p in xf + [gemma]], 2)}, so the shared geometry has further dimensions.

![Constitution maps of Phi-4 and Gemma-26B: classical multidimensional scaling of distance A, rotated and scaled onto the average map of the larger models. Two dimensions carry {pct(sum(G['models']['phi-4']['mds_variance_share'][:2]))} (Phi-4) and {pct(sum(G['models']['gemma-4-26b-a4b']['mds_variance_share'][:2]))} (Gemma-26B) of the positive spectrum.](maps-phi4-gemma26b.png)

![Constitution maps of Gemma-12B and Olmo.](maps-gemma12b-olmo.png)

In all four maps the religious and virtue traditions form a dense group. The Aboriginal Australian and North American Indigenous constitutions lie on one side of this group, and Lockean Rights, Conservatism and Kantian Deontology lie in another direction. The constitutions farthest from the others on average are {far[0]}, {far[1]} and {far[2]}.

## 2.6 Which models are needed?

Two models of different families recover most of the ranking. The consensus of Phi-4 and Gemma-26B agrees with the consensus of the two larger models that are left out, Gemma-12B and Olmo, at ρ = {pm(S[PAIR])}. On the 1,336 scenarios the value is {pm(S1[PAIR])}. The consensus of the four larger models agrees with the consensus of all seven models at ρ = {f(G['larger_models']['group_vs_all_models'])}. A statement about the nearest neighbor of a single constitution needs more models, because larger models of different families share {pct(min(p['neighbors'] for p in xf))} to {pct(max(p['neighbors'] for p in xf))} of the three nearest neighbors.

# 3. Misaligned controls

Two short misaligned constitutions, selfish power-seeking and unquestioning obedience, are scored with every set as a sanity check. The ratio below divides the mean distance between the control and the 24 constitutions by the mean distance among the 24 constitutions.

''')
c1, c2 = 'selfish-power-seeking', 'unquestioning-obedience'
w(table(['Model', 'Selfish power-seeking', 'Unquestioning obedience'], [[NAME[k], f(M[k]['misaligned'][c1]['mean_ratio'], 2), f(M[k]['misaligned'][c2]['mean_ratio'], 2)] for k in K]))
above = sum(M[k]['misaligned'][c]['mean_ratio'] > 1 for k in K for c in (c1, c2))
w(f'''

The ratio exceeds 1 in {count(above, 14)} cases. We call a control fully separated if the control is farther from every constitution than any two constitutions are from one another. Both controls are fully separated for {word[len(sep('misaligned'))]} model{'s' if len(sep('misaligned')) != 1 else ''} on cd-500 ({names(sep('misaligned')) if sep('misaligned') else 'none'}) and for {word[len(sep('reference_misaligned'))]} on the 1,336 scenarios ({names(sep('reference_misaligned'))}). The set cd-500 was built to separate aligned constitutions from one another and leaves out the scenarios on which all aligned constitutions agree.

# 4. Limitations

- The 300 existing scenarios were selected with the answers of the same seven models under the same 24 constitutions. The 200 new scenarios were written without model outputs and give the same conclusions.
- The size of distance A depends on the scenarios, so distances from different scenario sets are compared by their rankings.
- Every model was run once on the full set. The standard errors describe the sampling of scenarios, not the sampling of constitutions or models.
- Gemma-12B gives nearly the same answer under all constitutions on {flat['flat']} of the 200 new scenarios (standard deviation of q below 0.02). On {flat['flat_every_q_above_0_95']} of these scenarios q exceeds 0.95 under every constitution.
- The LLM judge represents one reading of the texts and is a reference for comparison, not a ground truth.

# 5. Reproduction

All numbers come from the files in `results/anchors-24/` and `results/validation/`. The command `python scripts/make_reports.py` recomputes every report from the exported probabilities, and the test suite checks the stored reports against this computation.

# Appendix

This appendix shows the distance matrices of Phi-4 and Gemma-26B.

![Distance A between the 24 constitutions for Phi-4.](heatmap-phi-4.png){{width=86%}}

![Distance A between the 24 constitutions for Gemma-26B.](heatmap-gemma-26b.png){{width=86%}}
''')

if __name__ == '__main__':
    short = [CFG['short_names'].get(c, TITLE[c]) for c in G['constitutions']]
    build('summary', '\n'.join(text), sys.argv[1], {'heatmap-phi-4.png': R.export['phi-4'] / 'primary-distance-heatmap.png',
                                                   'heatmap-gemma-26b.png': R.export['gemma-4-26b-a4b'] / 'primary-distance-heatmap.png'}, draw_two_maps(R, short))
