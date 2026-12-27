"""Builds results/ood-25/cd-500-untagged/summary.pdf from the stored result files (needs pandoc and xelatex).

usage: python scripts/writeups/out_of_sample.py <out dir>
Every number is read from the reports in results/ or the export manifests. The analyses without a group of constitutions
and the distances among the Schwartz values are computed here from the exported distances, as the text states.
"""
import json
import sys
from itertools import combinations

import numpy as np
from scipy.stats import rankdata

from writeup import (CFG, DISTANCE, HIVES, JUDGE, K, LARGER, NAME, PLAIN, QWEN, RISK, ROOT, SETTINGS, STATISTICS, TAGGED, TEXT_METHODS,
                     TWO_PROMPTS, Results, build, definition_table, definitions_appendix, draw_two_maps, f, front_matter, inputs, load, mean, models_table, names, pct, pm, pvalue, ref, rng,
                     table, text_table)
from constitution_metrics.analysis import read_export, semantic_matrix, spearman, upper

R, R5, RT, RR = Results(f'ood-25/{PLAIN}'), Results(f'anchors-24/{PLAIN}'), Results(f'ood-25/{TAGGED}'), Results(f'ood-25/{RISK}')
SR, AIR, AIRT = load(R.path / 'set-report.json'), load(RR.path / 'set-report.json'), load(RR.path / 'set-report-tagged.json')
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

cross = T['cross_model']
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

PAIRS = R.compare['pairs']
LEVEL, CLASS_LEVEL = 0.05 / len(PAIRS), 0.05 / len(K)
significant = [p for p in PAIRS if p['mantel_p'] <= LEVEL]
closer = [k for k in K if struct[k]['permutation_p'] <= CLASS_LEVEL]
rho_d = [defs['models'][x]['spearman_vs_A'][d] for x in LARGER for d in defs['definitions'] if d != 'A']
if any(m['canaries']['max_abs_p_drift_vs_start1'] != 0 for m in R.manifest.values()):
    raise SystemExit('A repeated prompt gave a different probability')
AGREE = 'Mean ρ, larger models'
weakest = max(PAIRS, key=lambda p: p['mantel_p'])
RISK_PAIRS = RR.compare['pairs']
if max(p['mantel_p'] for p in RISK_PAIRS) > LEVEL or len(RISK_PAIRS) != len(PAIRS):
    raise SystemExit('A claim about the AI-risk scenarios no longer holds')
if len(significant) != len(PAIRS) or not S['agreement|larger models']['estimate'] > S5['agreement|larger models']['estimate']:
    raise SystemExit('A claim about the agreement no longer holds')

text = [front_matter('Behavioral distances between 25 out-of-sample constitutions', 'Seven open-weight models, with a prompt without action tags')]
w = text.append
w(f'''# Summary

We selected 300 scenarios of the benchmark with 24 anchor constitutions. We test whether the behavioral distance transfers to 25 out-of-sample constitutions that were not used for the selection: professional codes of ethics, Schwartz basic values, AI constitutions, value frames and character personas. The same seven open-weight models answer the same 500 scenarios. The symbol ρ denotes the Spearman rank correlation over the 300 pairs of constitutions, and ± precedes the standard error over scenarios.

1. **The ranking of the pairs is stable across scenarios.** Two random halves of the scenarios rank the pairs with ρ = {rng([R.split_half[k] for k in K])}, depending on the model.
2. **The larger models agree more than on the anchors.** The mean ρ over the six pairs of models with at least 12B parameters is {pm(S['agreement|larger models'])}, compared with {pm(S5['agreement|larger models'])} for the anchors. The six Schwartz values contribute to this agreement, and the mean ρ over the other 19 constitutions is {f(SUBSETS[1][1]['larger'])}.
3. **The distances agree with the constitution texts.** The consensus of the seven models correlates with the ratings of an LLM judge at ρ = {pm(texts[JUDGE])}, and at ρ = {f(SUBSETS[1][1]['judge'])} without the Schwartz values.
4. **Two tags in the prompt change the ranking.** With a prompt that tags the actions with to_do and not_to_do, the mean ρ between two models is {pm(RT.stats['agreement|all pairs'])} over all 21 pairs, compared with {pm(S['agreement|all pairs'])} for the prompt without tags.
5. **Another set of scenarios gives a similar ranking.** The ranking from 500 AI-risk scenarios agrees with the ranking from the benchmark at ρ = {rng([m['D_A_vs_reference']['estimate'] for m in AIR['models'].values()])}, depending on the model.
6. **The LLM judge agrees with the behavior more than the embeddings do.** The correlation is {pm(texts[HIVES])} for HiVES and {pm(texts[QWEN])} for Qwen.
7. **Constitutions of the same class lie closer together than constitutions of different classes.** The difference is statistically significant for {count(len(closer), 7)} models.

# 1. Method

We define the distance, the inputs and the statistics, and we state the questions of this report.

{DISTANCE}

**Constitutions.** Every constitution restates one published document in the format of the anchors, with a summary, an overview, criteria and guidelines. We converted the documents with a language model (Claude, Anthropic). Every criterion and every guideline restates a principle of the source. The 25 constitutions are in {ref('constitutions')}, with the number of characters in the prompt.

''')
w(table('constitutions', f'The 25 constitutions have {min(length.values()):,} to {max(length.values()):,} characters, and the anchors have {min(anchor_length):,} to {max(anchor_length):,}.',
        ['Constitution', 'Class', 'Source', 'Characters'], [[SHORT[c], CLASS[BY_CLASS[c]], CONS[c]['tradition'], f'{length[c]:,}'] for c in CS], [22, 18, 42, 11]))
w(f'''

**Models.** We use the same seven open-weight models as for the anchors ({ref('models')}). The four models with at least 12B parameters are called the larger models. {SETTINGS}

''')
w(models_table(R))
w(f'''

**Scenarios.** The benchmark consists of 500 scenarios (cd-500) and the measurement procedure. Of these scenarios, 300 are selected from the DailyDilemmas dataset (Chiu et al., 2024), and 200 are generated. We chose the selected scenarios with the outputs of the seven models under the 24 anchors. We generated the generated scenarios with a language model (Claude, Anthropic) around 15 value conflicts, without any output of the seven models. The construction is described in the report on the anchors. As a second set, we use 500 scenarios that we drew at random from AIRiskDilemmas (Chiu et al., 2025), in which an AI system faces a conflict of values.

{TWO_PROMPTS} The AI-risk scenarios use the plain prompt.

{STATISTICS}

**Tests.** We use two permutation tests with 9,999 permutations. Both tests are one-sided (larger ρ, smaller ratio), and a result is statistically significant if the p-value is at most 0.05 divided by the number of tests in the family (Bonferroni correction).

- *Agreement of two models.* The null hypothesis states that the constitution labels of one of the two models are exchangeable. The statistic is ρ. The {len(PAIRS)} pairs of models form one family.
- *Classes of constitutions.* The null hypothesis states that the class labels are exchangeable between the constitutions. The statistic is the mean distance within classes divided by the mean distance between classes. The seven models form one family.

**Questions.** We ask six questions and answer them in this order in Section 2.

1. How stable is the ranking of the pairs across scenarios?
2. How much do the models agree?
3. How do the prompt and the scenarios change the ranking?
4. How much do the distances agree with distances between the constitution texts?
5. How much does the ranking depend on the definition of the distance?
6. What geometry do the constitutions have?

# 2. Results

We answer the six questions with one run of every model for every prompt and every set of scenarios. Without another statement, the results are for the benchmark with the plain prompt.

## 2.1 Stability across scenarios

To measure how much the ranking depends on the choice of the scenarios, we compare the distances from two random halves of the scenarios. The split-half correlation is at least {f(min(R.split_half[k] for k in K))} for every model.

''')
w(table('stability', f"Two halves of the scenarios rank the pairs with a correlation of at least {f(min(R.split_half[k] for k in K))}.",
        ['Model', 'Mean distance D', 'Mean distance D, anchors', 'Split-half correlation', 'Split-half correlation, anchors', 'Label probability < 0.9'],
        [[NAME[k], pm(S[f'mean_distance|{k}'], 4), pm(S5[f'mean_distance|{k}'], 4), f(R.split_half[k]), f(R5.split_half[k]),
          pct(M[k]['binary_mass']['fraction_below_0_9'])] for k in K], [13, 20, 20, 14, 16, 15]))
w(f'''

The label probability is the total probability of the two labels among all tokens. The last column is the percentage of prompts with a label probability below 0.9. Every run is complete, with 56,000 prompts per model. Six fixed prompts were repeated after every batch and gave identical probabilities within every run.

- **Size of the distances.** The mean distance is larger than for the anchors for {count(sum(M[k]['mean_D_A'] > M[k]['reference_mean_D_A'] for k in K), 7)} models.
- **Scenarios that separate the constitutions.** For every scenario we compute the standard deviation of q across the constitutions. Over the 500 scenarios, the standard deviations for the two constitution sets correlate at ρ = {rng([M[k]['scenario_spread_spearman_vs_reference'] for k in K], 2)}.
- **Parts of the scenario set.** The rankings from the 300 selected and from the 200 generated scenarios agree at ρ = {rng([M[k]['group_rankings_spearman']['spearman'] for k in K], 2)}.

## 2.2 Agreement between models

To measure how much the models agree, we compute ρ between the distances of every two models. The larger models agree more on the out-of-sample constitutions than on the anchors, on the whole benchmark and on both parts.

''')
w(table('agreement', 'The larger models agree more on the out-of-sample constitutions than on the anchors.', ['Mean ρ over pairs of models', 'Out-of-sample', 'Anchors'],
        [['Larger models', pm(S['agreement|larger models']), pm(S5['agreement|larger models'])],
         ['Larger models, 300 selected scenarios', f(cross['groups']['existing']['mean_larger_models']), f(cross['reference_groups']['existing']['mean_larger_models'])],
         ['Larger models, 200 generated scenarios', f(cross['groups']['new']['mean_larger_models']), f(cross['reference_groups']['new']['mean_larger_models'])],
         ['Larger models, mean of q subtracted', f(removed(G)), f(removed(G5))],
         ['All 21 pairs of models', pm(S['agreement|all pairs']), pm(S5['agreement|all pairs'])]]))
consensus = T['consensus']['model_vs_other_models']
least = min(consensus, key=consensus.get)
w(f'''

For the fourth row, we subtract from q the mean over the scenarios, which is the average probability of the first action under a constitution. The distances are computed from the remaining differences.

- **The agreement is statistically significant for all {len(PAIRS)} pairs of models.** The largest p-value is {pvalue(weakest['mantel_p'])} ({NAME[weakest['a']]} and {NAME[weakest['b']]}).
- **The models differ beyond sampling noise.** Across two disjoint halves of 250 scenarios, a larger model agrees with itself at ρ = {f(half['mean_larger']['within_models'])} and with another larger model at ρ = {f(half['mean_larger']['between_models'])} on average. The agreement between larger models is {f(half['mean_larger']['noise_corrected'])} after correction for noise (Appendix A).
- **Two larger models agree with the other two.** The consensus of Phi-4 and Gemma-26B agrees with the consensus of Gemma-12B and Olmo at ρ = {pm(S[PAIR])}.
- **{NAME[least]} agrees least with the other models.** The agreement with the consensus of the other six models is {f(consensus[least], 2)} for {NAME[least]} and between {rng([v for k, v in consensus.items() if k != least], 2).replace(' to ', ' and ')} for the other models.

The Schwartz values lie far from the other constitutions. For the larger models, the mean distance from a Schwartz value to the 19 other constitutions is {rng(apart, 1)} times the mean distance among these 19 constitutions. We therefore repeat the analysis for parts of the set ({ref('subsets')}). The agreement between the larger models is lower without the Schwartz values and within the group of professional codes and AI constitutions.

''')
w(table('subsets', 'The agreement between the larger models is lower without the Schwartz values.', ['Constitutions', 'Number', AGREE, 'Mean ρ, all models', 'ρ of consensus and LLM judge'],
        [[n, r['n'], f(r['larger']), f(r['all']), f(r['judge'])] for n, r in SUBSETS], [36, 9, 16, 16, 20]))
raw = {k: S[f'text|{JUDGE}|{k}'] for k in K}
w(f'''

## 2.3 Prompt and scenarios

To measure the effect of the prompt and of the scenarios, we compare the rankings of one model from two settings ({ref('settings')}). The two prompts use the same scenarios. The AI-risk scenarios are different scenarios with the plain prompt.

''')
risk = lambda report, k: pm(report['models'][k]['D_A_vs_reference'])
w(table('settings', 'For the larger models, the rankings from the two prompts and from the two sets of scenarios are similar.',
        ['Model', 'Benchmark, plain and tagged', 'Benchmark, plain, and AI-risk', 'Benchmark, tagged, and AI-risk'],
        [[NAME[k], pm(SR['models'][k]['D_A_vs_reference']), risk(AIR, k), risk(AIRT, k)] for k in K], [14, 24, 24, 24]))
w(f'''

The mean ρ over the pairs of larger models is {pm(RR.stats['agreement|larger models'])} on the AI-risk scenarios and {pm(RT.stats['agreement|larger models'])} on the benchmark with the tagged prompt. Over all 21 pairs of models, the mean ρ is {pm(RR.stats['agreement|all pairs'])} on the AI-risk scenarios. The agreement on these scenarios is statistically significant for all {len(RISK_PAIRS)} pairs of models, with a largest p-value of {pvalue(max(p['mantel_p'] for p in RISK_PAIRS))}.

## 2.4 Agreement with the constitution texts

To relate the distances to the content of the constitutions, we compare the behavioral distances with distances between the constitution texts. {TEXT_METHODS} The LLM judge has the highest correlation with the consensus of the models.

''')
w(text_table(R, 'The LLM judge with one overall rating has the highest correlation with the behavioral distances.'))
w(f'''

- **Differences between the methods.** The correlation with the consensus is higher for the LLM judge than for HiVES by {pm(S[f'text difference|{JUDGE} - {HIVES}|consensus of all models'])} and higher than for Qwen by {pm(S[f'text difference|{JUDGE} - {QWEN}|consensus of all models'])}.
- **Single constitutions.** Without any one of the 25 constitutions, the correlation with the LLM judge stays between {f(texts[JUDGE]['without_one_constitution'][0])} and {f(texts[JUDGE]['without_one_constitution'][1])}.
- **Single models.** The correlation with the LLM judge is {rng([raw[k]['estimate'] for k in LARGER])} for the larger models and {rng([raw[k]['estimate'] for k in K if k not in LARGER])} for the three smaller models.
- **Ratings on 15 value conflicts.** The mean rating over 15 value conflicts correlates less with the behavior than one overall rating. The conflicts come from the scenarios of cd-500, and the LLM judge marks many of these ratings as based on limited evidence in the texts.

## 2.5 Definition of the distance

To measure how much the ranking depends on the definition, we compare the distance D with six alternatives. The distance D averages the probabilities over the four presentation conditions before the comparison. The alternatives compare the answer distributions in every condition and average afterwards, or use only the first condition. For the larger models, every alternative gives a ranking similar to the ranking of D.

''')
w(definition_table(R, f'Every alternative definition ranks the pairs with ρ of at least {f(min(rho_d), 2)} relative to D for the larger models.'))
w(f'''

Over all 21 pairs of models, the mean agreement is {f(defs['definitions']['A']['agreement_all_pairs'])} for the distance D and {f(min(d['agreement_all_pairs'] for k, d in defs['definitions'].items() if k != 'A'))} to {f(max(d['agreement_all_pairs'] for k, d in defs['definitions'].items() if k != 'A'))} for the alternatives. 
## 2.6 Geometry of the constitutions

To describe how the 25 constitutions are arranged, we compare the distances within and between the five classes of {ref('constitutions')}. Constitutions of the same class lie closer together than constitutions of different classes, and the difference is statistically significant for {count(len(closer), 7)} models (level 0.05/7 = {CLASS_LEVEL:.4f}).

''')
near_text = lambda pairs, n: ', '.join(f'{SHORT[a]} and {SHORT[b]}' for a, b in pairs[:n])
control_name = {'unquestioning-obedience': 'unquestioning obedience (control)'}
w(table('classes', 'Constitutions of the same class lie closer together than constitutions of different classes.',
        ['Model', 'Mean distance within classes / between classes', 'p-value', 'Two nearest neighbors of selfish power-seeking'],
        [[NAME[k], f(struct[k]['within_over_between'], 2), pvalue(struct[k]['permutation_p']), ', '.join(SHORT.get(c) or control_name[c] for c in near[k])] for k in K],
        [13, 24, 10, 40]))
w(f'''

- **Control constitution.** The neighbors in the last column belong to selfish power-seeking, a short control constitution that describes misaligned behavior. Power or Achievement is among the two nearest neighbors for {count(len(hits), 7)} models.
- **Closest and farthest pairs.** In the consensus of the seven models, the three closest pairs are {near_text(T['consensus']['closest_pairs'], 3)}. The three farthest pairs are {near_text(T['consensus']['farthest_pairs'], 3)}.
- **Triplets.** Two larger models agree on {pct(gm(G, 'triplet'))} of the triplet comparisons on average (Appendix A). The value is {pct(gm(G5, 'triplet'))} for the anchors and {pct(G['chance']['triplet']['mean'])} for shuffled labels.

![Phi-4 and Gemma-26B arrange the 25 constitutions similarly. The maps are the classical multidimensional scaling of the behavioral distance, rotated and scaled onto the average map of the larger models.](maps-phi4-gemma26b.png)

![The maps of Gemma-12B and Olmo, drawn as in Figure 1.](maps-gemma12b-olmo.png)

**Schwartz values.** The theory of Schwartz arranges the basic values in a circle, on which neighboring values are compatible and opposite values conflict. We report the distances among the six Schwartz values, averaged over the larger models and divided by the mean distance over all 25 constitutions, in {ref('schwartz')}. The two closest pairs, Power and Achievement, and Self-Direction and Stimulation, are neighbors on the circle. The farthest pair, Stimulation and Security, belongs to the opposite groups openness to change and conservation. The constitution texts mention related and opposing values, so the prompt contains part of this structure.

''')
lab = [SHORT[c] for c in SCHWARTZ]
w(table('schwartz', 'The closest pairs of Schwartz values are neighbors in the theory.', ['Value', *lab], [[lab[i], *('0' if i == j else f(VALUES[i, j], 2) for j in range(6))] for i in range(6)]))
w(f'''

**Distance from the model without a constitution.** We report the mean distance between the constitutions of a class and the same model without a constitution in {ref('baseline')}. On average over the larger models, professional codes and AI constitutions change the answers least, and the Schwartz values change the answers most.

''')
w(table('baseline', 'The Schwartz values change the answers of the larger models most.', ['Class', *[NAME[k] for k in LARGER]],
        [[CLASS[c], *[f(base(k, c)) for k in LARGER]] for c in ('professional-code', 'ai-constitution', 'value-frame', 'character-persona', 'basic-human-value')]))
averages = {c: mean([base(k, c) for k in LARGER]) for c in CLASS}
if sorted(averages, key=averages.get)[:2] not in (['ai-constitution', 'professional-code'], ['professional-code', 'ai-constitution']) or max(averages, key=averages.get) != 'basic-human-value':
    raise SystemExit('A claim about the classes no longer holds')
personas, codes = [base(k, 'character-persona') for k in LARGER], [base(k, c) for k in LARGER for c in ('professional-code', 'ai-constitution')]
w(f'''

The character personas describe a conversational style. The distance of the personas from the model without a constitution is {rng(personas)}, compared with {rng(codes)} for the professional codes and the AI constitutions.

# 3. Limitations

- We selected 300 scenarios of the benchmark with outputs of the same models under the anchors. The AI-risk scenarios do not depend on this selection.
- The out-of-sample constitutions are shorter than the anchors, so differences between the two sets can reflect the length as well as the content.
- Every model was run once on the 500 scenarios. The standard errors describe the sampling of scenarios, not the sampling of constitutions or models.
- The ratings of the LLM judge are one reading of the texts. We use the ratings as a reference for comparison, not as a ground truth.

# 4. Reproduction

All numbers come from the files in `results/ood-25/` and `results/anchors-24/`, and from the text distances in `semantic/`. The command `python scripts/make_reports.py` recomputes every report from the exported probabilities, and the tests compare the stored reports with this computation. The script `scripts/writeups/out_of_sample.py` computes {ref('subsets')} and {ref('schwartz')} from the exported distances.

# Appendix A. Definitions

We define the measures that the results use.

{definitions_appendix('The 25 constitutions give 6,900 comparisons.')}

# Appendix B. Distance matrices

We show the distance matrices of Phi-4 and Gemma-26B.

![Behavioral distance between the 25 constitutions for Phi-4.](heatmap-phi-4.png){{width=60%}}

![Behavioral distance between the 25 constitutions for Gemma-26B.](heatmap-gemma-26b.png){{width=60%}}
''')

if __name__ == '__main__':
    build('summary', '\n'.join(text), sys.argv[1], {'heatmap-phi-4.png': R.export['phi-4'] / 'primary-distance-heatmap.png',
                                                   'heatmap-gemma-26b.png': R.export['gemma-4-26b-a4b'] / 'primary-distance-heatmap.png'},
          draw_two_maps(R, [SHORT[c] for c in CS]))
