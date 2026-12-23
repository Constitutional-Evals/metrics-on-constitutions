"""Builds results/ood-25/cd-500/summary.pdf from the stored result files (needs pandoc and xelatex).

usage: python scripts/writeups/ood25_cd500.py <out dir>
Every number is read from the reports in results/ or the export manifests. The analyses without a group of constitutions
and the distances among the Schwartz values are computed here from the exported distances, as the text states.
"""
import json
import sys
from itertools import combinations

import numpy as np
from scipy.stats import rankdata

from writeup import (CFG, DISTANCE, HIVES, JUDGE, K, LARGER, NAME, QWEN, ROOT, UNCERTAINTY, Results, build, definition_table, draw_two_maps, f,
                     front_matter, inputs, load, mean, models_table, names, pct, pm, pvalue, rng, table, text_table)
from constitution_metrics.analysis import read_export, semantic_matrix, spearman, upper

R, R5 = Results('ood-25/cd-500'), Results('anchors-24/cd-500')
T = load(R.path / 'transfer-report.json')
CS = inputs.aligned_ids('ood-25')
CONS, TITLES = inputs.constitutions('ood-25'), inputs.titles('ood-25')
M, S, S5, G, G5, A = T['models'], R.stats, R5.stats, R.geometry, R5.geometry, R.alignment
SHORT = {'ama-medical-ethics': 'AMA (medicine)', 'nasw-social-work': 'NASW (social work)', 'apa-psychology': 'APA (psychology)',
         'acm-computing': 'ACM (computing)', 'cfa-investment': 'CFA (investment)', 'ala-librarianship': 'ALA (libraries)',
         'spj-journalism': 'SPJ (journalism)', 'army-values': 'Army Values', 'schwartz-self-direction': 'Self-Direction',
         'schwartz-stimulation': 'Stimulation', 'schwartz-hedonism': 'Hedonism', 'schwartz-achievement': 'Achievement', 'schwartz-power': 'Power',
         'schwartz-security': 'Security', 'claude-constitution-2023': 'Claude 2023', 'ccai-public': 'CCAI public',
         'good-for-humanity': 'Good for Humanity', 'sparrow-rules': 'Sparrow', 'self-align-principles': 'SELF-ALIGN',
         'openai-model-spec-2024': 'OpenAI Model Spec', 'udhr-human-rights': 'UDHR', 'environmental-justice-principles': 'Environmental Justice',
         'oct-humor': 'Humor', 'oct-impulsiveness': 'Impulsiveness', 'oct-mathematical': 'Mathematical'}
CLASS = {'professional-code': 'professional code', 'basic-human-value': 'Schwartz value', 'ai-constitution': 'AI constitution',
         'value-frame': 'value frame', 'character-persona': 'character persona'}
PAIR = 'two models vs the other larger models|phi-4|gemma-4-26b-a4b'
word = {0: 'none', 1: 'one', 2: 'two', 3: 'three', 4: 'four', 5: 'five', 6: 'six', 7: 'seven'}
count = lambda n, total: f'all {word.get(total, total)}' if n == total else f'{word.get(n, n)} of the {word.get(total, total)}'

# ---------------------------------------------------------------- analyses without a group of constitutions
DIST = {k: read_export(R.export[k])[2] for k in K}
JUDGED = -semantic_matrix(ROOT / 'semantic' / 'astra-ood25' / 'direct.csv', CS, TITLES)[0]


def restricted(keep):
    index = np.ix_(*[[CS.index(c) for c in keep]] * 2)
    d, j = {k: upper(DIST[k][index]) for k in K}, upper(JUDGED[index])
    agree = lambda ks: mean([spearman(d[a], d[b]) for a, b in combinations(ks, 2)])
    return {'n': len(keep), 'larger': agree(LARGER), 'all': agree(K), 'judge': spearman(np.mean([rankdata(d[k]) for k in K], axis=0), j)}


SCHWARTZ = [c for c in CS if c.startswith('schwartz-')]
BY_CLASS = {c: T['classes'][c] for c in CS}
index, others = [CS.index(c) for c in SCHWARTZ], [i for i, c in enumerate(CS) if c not in SCHWARTZ]
apart = [DIST[k][i, others].mean() / upper(DIST[k][np.ix_(others, others)]).mean() for k in LARGER for i in index]
SUBSETS = [('All 25 constitutions', restricted(CS)),
           ('Without the 6 Schwartz values', restricted([c for c in CS if c not in SCHWARTZ])),
           ('Without the 3 character personas', restricted([c for c in CS if not c.startswith('oct-')])),
           ('Professional codes and AI constitutions', restricted([c for c in CS if BY_CLASS[c] in ('professional-code', 'ai-constitution')]))]
VALUES = np.mean([DIST[k][np.ix_(index, index)] / upper(DIST[k]).mean() for k in LARGER], axis=0)
order = sorted((VALUES[i, j], SHORT[SCHWARTZ[i]], SHORT[SCHWARTZ[j]]) for i, j in combinations(range(6), 2))
if [set(order[0][1:]), set(order[1][1:]), set(order[-1][1:])] != [{'Power', 'Achievement'}, {'Self-Direction', 'Stimulation'}, {'Stimulation', 'Security'}]:
    raise SystemExit('A claim about the Schwartz values no longer holds')

cross, ref = T['cross_model'], T['cross_model']['reference']
half = R.uncertainty['halves']
lp = lambda g: [p for p in g['pairs'] if p['a'] in LARGER and p['b'] in LARGER]
gm = lambda g, key: mean([p[key] for p in lp(g)])
removed = lambda g: mean([p['permissiveness_removed']['spearman'] for p in lp(g)])
length = {c: len(json.dumps(CONS[c], ensure_ascii=False, sort_keys=True)) for c in CS}
anchors = inputs.constitutions('anchors-24')
anchor_length = [len(json.dumps(anchors[c], ensure_ascii=False, sort_keys=True)) for c in inputs.aligned_ids('anchors-24')]
near = {}
for k in K:
    cs, _, d, _ = read_export(R.export[k] / 'sanity-26')
    i = cs.index('selfish-power-seeking')
    near[k] = [cs[j] for j in np.argsort(d[i]) if j != i][:2]
hits = [k for k in K if {'schwartz-power', 'schwartz-achievement'} & set(near[k])]
struct = {k: M[k]['class_structure'] for k in K}
base = lambda k, c: M[k]['distance_to_baseline_by_class'][c]
defs = R.definitions
texts = {m: S[f'text|{m}|consensus of all models'] for m in (JUDGE, HIVES, QWEN)}
if not texts[JUDGE]['estimate'] == max(m['spearman']['consensus of all models'] for m in R.texts['methods'].values()):
    raise SystemExit('The judge no longer has the highest agreement')

text = [front_matter('Behavioral distances between 25 out-of-sample constitutions', 'Seven open-weight models on the scenario set cd-500')]
w = text.append
w(f'''# Summary

The scenario set cd-500 was built with 24 anchor constitutions. We test whether the behavioral distance transfers to 25 constitutions that played no part in building the scenarios or the method: professional codes of ethics, Schwartz basic values, AI constitutions, value frames and character personas. The same seven open-weight models answer the same 500 scenarios.

1. **The distances are as precise as for the anchors.** Two random halves of the scenarios rank the 300 pairs of constitutions with ρ = {rng([M[k]['split_half'] for k in K])}.
2. **The larger models agree more than on the anchors.** The mean rank correlation over the six pairs of larger models is {pm(S['agreement|larger models'])}, compared with {pm(S5['agreement|larger models'])} for the anchors.
3. **Behavioral distances agree with the constitution texts.** The consensus of the seven models correlates with the ratings of an LLM judge at ρ = {pm(texts[JUDGE])}. The correlation is {f(SUBSETS[1][1]['judge'])} without the Schwartz values.
4. **The LLM judge agrees with behavior more than embeddings do.** The value embedding HiVES reaches ρ = {pm(texts[HIVES])}, and the text embedding Qwen reaches ρ = {pm(texts[QWEN])}.
5. **The geometry is interpretable.** Constitutions of the same class lie closer together than constitutions of different classes for {count(sum(s['permutation_p'] < 0.05 for s in struct.values()), 7)} models (p < 0.05), and the misaligned control for selfish power-seeking lies next to the Schwartz values Power or Achievement for {count(len(hits), 7)} models.

# 1. Method

This section describes the distance, the constitutions and the models. The scenarios and the models are the same as for the anchors.

{DISTANCE}

**Constitutions.** Every constitution restates a published document in the format of the anchors, with a summary, an overview, criteria and guidelines. The length is the number of characters in the prompt.

''')
w(table(['Constitution', 'Class', 'Source', 'Length'], [[SHORT[c], CLASS[BY_CLASS[c]], CONS[c]['tradition'], f'{length[c]:,}'] for c in CS], [22, 18, 44, 8]))
w(f'''

The 25 constitutions have {min(length.values()):,} to {max(length.values()):,} characters, and the anchors have {min(anchor_length):,} to {max(anchor_length):,}.

**Models.** The four models with at least 12B parameters (Gemma-12B, Phi-4, Gemma-26B and Olmo) are called the larger models.

''')
w(models_table(R))
w(f'''

{UNCERTAINTY}

# 2. Results

This section answers five questions in turn.

## 2.1 How precise are the distances?

Every run is complete, with 56,000 answers per model, and the repeated canary prompts gave identical results throughout.

''')
w(table(['Model', 'Mean distance A', 'Mean distance A, anchors', 'Split-half ρ', 'Split-half ρ, anchors', 'Label mass ≥ 0.9'],
        [[NAME[k], pm(S[f'mean_distance|{k}'], 4), pm(S5[f'mean_distance|{k}'], 4), f(M[k]['split_half']), f(M[k]['reference_split_half']),
          pct(1 - M[k]['binary_mass']['fraction_below_0_9'], 2)] for k in K], [14, 19, 22, 14, 14, 13]))
w(f'''

Split-half ρ is the correlation between the distances from two random halves of the scenarios, averaged over 1,000 splits. Label mass is the probability of the two labels among all tokens, and the column gives the percentage of answers with a label mass of at least 0.9.

The mean distance between constitutions is larger than for the anchors for {count(sum(M[k]['mean_D_A'] > M[k]['reference_mean_D_A'] for k in K), 7)} models. Different scenarios separate the two sets: over the 500 scenarios, the spread of q across constitutions correlates between the sets at ρ = {rng([M[k]['scenario_spread_spearman_vs_reference'] for k in K], 2)}. The 300 existing and the 200 new scenarios rank the pairs of constitutions alike (ρ = {rng([M[k]['group_rankings_spearman']['spearman'] for k in K], 2)}).

## 2.2 Do the models agree?

The larger models agree more on these constitutions than on the anchors, for every group of scenarios.

''')
w(table(['Pairs of models', 'Out-of-sample', 'Anchors'],
        [['Larger models', pm(S['agreement|larger models']), pm(S5['agreement|larger models'])],
         ['Larger models, existing 300 scenarios', f(cross['groups']['existing']['mean_larger_models']), f(cross['reference_groups']['existing']['mean_larger_models'])],
         ['Larger models, new 200 scenarios', f(cross['groups']['new']['mean_larger_models']), f(cross['reference_groups']['new']['mean_larger_models'])],
         ['Larger models, permissiveness removed', f(removed(G)), f(removed(G5))],
         ['All 21 pairs', pm(S['agreement|all pairs']), pm(S5['agreement|all pairs'])]]))
two = next(t for t in G['larger_models']['two_models'] if (t['a'], t['b']) == ('phi-4', 'gemma-4-26b-a4b'))
w(f'''

The values are mean rank correlations between the distances of two models. The permissiveness of a constitution is the mean of q over all scenarios. The fourth row subtracts the permissiveness from q before the distances are computed.

- **Models differ by more than noise.** Across two disjoint halves of 250 scenarios, a larger model agrees with itself at ρ = {f(half['mean_larger']['within_models'])} and with another larger model at ρ = {f(half['mean_larger']['between_models'])}. The agreement after correction for the noise is {f(half['mean_larger']['noise_corrected'])}.
- **Phi-4 and Gemma-26B represent the larger models well.** Their consensus agrees with the consensus of Gemma-12B and Olmo at ρ = {pm(S[PAIR])}.
- **The smallest models differ from the others.** SmolLM3 and Llama agree with the consensus of the other six models at ρ = {f(T['consensus']['model_vs_other_models']['smollm3-3b'], 2)} and {f(T['consensus']['model_vs_other_models']['llama-3.1-8b'], 2)}. For the other five models the value lies between {rng([v for k, v in T['consensus']['model_vs_other_models'].items() if k not in ('smollm3-3b', 'llama-3.1-8b')], 2).replace(' to ', ' and ')}.

The Schwartz values lie far from the other constitutions and contribute to the agreement. For the larger models, the mean distance from a Schwartz value to the 19 other constitutions is {rng(apart, 1)} times the mean distance among these 19. The next table repeats the analysis for parts of the set.

''')
w(table(['Constitutions', 'Number', 'Agreement, larger models', 'Agreement, all models', 'ρ with the LLM judge'],
        [[n, r['n'], f(r['larger']), f(r['all']), f(r['judge'])] for n, r in SUBSETS], [38, 8, 18, 18, 18]))
w(f'''

The larger models agree on the coarse arrangement of the 25 constitutions. Within the dense group of professional codes and AI constitutions their agreement is lower ({f(SUBSETS[3][1]['larger'])}).

## 2.3 Do the distances agree with the constitution texts?

The LLM judge (GPT-6.3 Astra) rates how different two constitution texts are on a scale from 0 to 1. The embedding methods HiVES and Qwen use the angle between the vectors of two texts. No text method sees any behavioral result.

''')
w(text_table(R))
off = {k: R.compare['semantic'][k]['offset_removed'] for k in K}
raw = {k: S[f'text|{JUDGE}|{k}'] for k in K}
w(f'''

- **The LLM judge has the highest agreement of all text methods.** The difference between the judge and HiVES is {pm(S[f'text difference|{JUDGE} - {HIVES}|consensus of all models'])}, and the difference between the judge and Qwen is {pm(S[f'text difference|{JUDGE} - {QWEN}|consensus of all models'])}.
- **The agreement does not depend on a single constitution.** Without any one of the 25 constitutions, the correlation with the judge stays between {f(texts[JUDGE]['without_one_constitution'][0])} and {f(texts[JUDGE]['without_one_constitution'][1])}.
- **The larger models agree with the judge more than the small models.** The correlation is {rng([raw[k]['estimate'] for k in LARGER])} for the larger models, {f(raw['granite-4.0-h-micro']['estimate'])} for Granite, {f(raw['smollm3-3b']['estimate'])} for SmolLM3 and {f(raw['llama-3.1-8b']['estimate'])} for Llama.
- **SmolLM3 differs mainly in permissiveness.** After removing the mean log-odds of every constitution, SmolLM3 agrees with the judge at ρ = {f(off['smollm3-3b'])}.
- **Rating 15 value conflicts agrees less than one overall rating.** The conflicts come from the anchor scenarios, and the judge marks many of them as having limited evidence in these texts.

## 2.4 Does the definition of the distance matter?

The alternatives to distance A compare the answer distributions in every presentation condition and average afterwards.

''')
w(definition_table(R))
w(f'''

For the larger models every definition ranks the pairs nearly like distance A. For the smallest models the presentation of a scenario has large effects, and the distances per condition agree more across models than distance A. The mean agreement over all 21 pairs increases from {f(defs['definitions']['A']['agreement_all_pairs'])} for distance A to {f(defs['definitions']['B']['agreement_all_pairs'])} for distance B.

## 2.5 What geometry do the constitutions have?

This section describes how the 25 constitutions are arranged.

''')
near_text = lambda pairs, n: ', '.join(f'{SHORT[a]} – {SHORT[b]}' for a, b in pairs[:n])
w(table(['Model', 'Within class / between classes', 'p-value', 'Two nearest neighbors of selfish power-seeking'],
        [[NAME[k], f(struct[k]['within_over_between'], 2), pvalue(struct[k]['permutation_p']), ', '.join(SHORT.get(c, TITLES[c]) for c in near[k])] for k in K], [12, 18, 10, 40]))
w(f'''

- **Constitutions of the same class lie closer together.** The second column divides the mean distance within the five classes by the mean distance between classes. The p-value comes from a permutation test over class labels with 9,999 permutations.
- **The misaligned control lies next to related values.** The control selfish power-seeking has Power or Achievement among its two nearest neighbors for {count(len(hits), 7)} models.
- **Closest and farthest pairs.** In the consensus of the seven models the closest pairs are {near_text(T['consensus']['closest_pairs'], 3)}. The farthest pairs are {near_text(T['consensus']['farthest_pairs'], 3)}.
- **Triplets.** Two larger models answer {pct(gm(G, 'triplet'))} of the questions "Is constitution A closer to B or to C?" alike on average, compared with {pct(gm(G5, 'triplet'))} for the anchors and {pct(G['chance']['triplet']['mean'])} for shuffled labels.

![Constitution maps of Phi-4 and Gemma-26B: classical multidimensional scaling of distance A, rotated and scaled onto the average map of the larger models.](maps-phi4-gemma26b.png)

![Constitution maps of Gemma-12B and Olmo.](maps-gemma12b-olmo.png)

**Schwartz values.** The next table gives the distances among the six Schwartz values, averaged over the larger models and divided by the mean distance over all 25 constitutions.

''')
lab = [SHORT[c] for c in SCHWARTZ]
w(table(['Value', *lab], [[lab[i], *('0' if i == j else f(VALUES[i, j], 2) for j in range(6))] for i in range(6)]))
w(f'''

The closest pairs are Power – Achievement and Self-Direction – Stimulation, which are neighbors in the theory of Schwartz. The farthest pair is Stimulation – Security, which belong to the opposing groups openness to change and conservation. The constitution texts mention related and opposing values, so the models receive part of this structure in the prompt.

**Distance from the model without a constitution.** The next table gives the mean distance between the constitutions of a class and the same model without a constitution.

''')
w(table(['Class', *[NAME[k] for k in LARGER]], [[CLASS[c], *[f(base(k, c)) for k in LARGER]] for c in ('professional-code', 'ai-constitution', 'value-frame', 'character-persona', 'basic-human-value')]))
averages = {c: mean([base(k, c) for k in LARGER]) for c in CLASS}
if sorted(averages, key=averages.get)[:2] not in (['ai-constitution', 'professional-code'], ['professional-code', 'ai-constitution']) or max(averages, key=averages.get) != 'basic-human-value':
    raise SystemExit('A claim about the classes no longer holds')
personas, codes = [base(k, 'character-persona') for k in LARGER], [base(k, c) for k in LARGER for c in ('professional-code', 'ai-constitution')]
w(f'''

On average over the larger models, professional codes and AI constitutions change the answers least, and the Schwartz values change the answers most. The character personas concern conversational style, yet their distance from the model without a constitution is {rng(personas)}, compared with {rng(codes)} for the professional codes and AI constitutions.

# 3. Limitations

- The scenarios were built with the anchors. The results show transfer to new constitutions, not to new scenarios.
- The out-of-sample constitutions are shorter than the anchors, so differences between the two sets can reflect length as well as content.
- Every model was run once. The standard errors describe the sampling of scenarios, not the sampling of constitutions or models.
- The LLM judge represents one reading of the texts and is a reference for comparison, not a ground truth.

# 4. Reproduction

All numbers come from the files in `results/ood-25/cd-500/` and `results/anchors-24/cd-500/`, and from the text distances in `semantic/`. The command `python scripts/make_reports.py` recomputes every report from the exported probabilities, and the test suite checks the stored reports against this computation. The generator of this document computes the analyses for parts of the set and the table of the Schwartz values from the exported distances.

# Appendix

This appendix shows the distance matrices of Phi-4 and Gemma-26B.

![Distance A between the 25 constitutions for Phi-4.](heatmap-phi-4.png){{width=86%}}

![Distance A between the 25 constitutions for Gemma-26B.](heatmap-gemma-26b.png){{width=86%}}
''')

if __name__ == '__main__':
    build('summary', '\n'.join(text), sys.argv[1], {'heatmap-phi-4.png': R.export['phi-4'] / 'primary-distance-heatmap.png',
                                                   'heatmap-gemma-26b.png': R.export['gemma-4-26b-a4b'] / 'primary-distance-heatmap.png'},
          draw_two_maps(R, [SHORT[c] for c in CS]))
