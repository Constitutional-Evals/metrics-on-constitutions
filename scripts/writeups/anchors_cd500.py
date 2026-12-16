"""Builds results/anchors-24/cd-500/summary.pdf (Markdown -> PDF) from the committed result files.

usage: python scripts/writeups/anchors_cd500.py <repository root> <out dir>     (needs pandoc and xelatex)
Every number comes from results/anchors-24/cd-500/{set-report,geometry,compare}.json,
results/anchors-24/granite-1336/geometry.json and the export manifests. The semantic comparison uses the LLM judge's
ratings in semantic/astra-anchors24/direct.csv (the same protocol as for ood-25).
"""
import json
import shutil
import subprocess
import sys
from pathlib import Path

PKG, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
sys.path.insert(0, str(PKG / 'src'))
from constitution_metrics import inputs  # noqa: E402
from constitution_metrics.runner import load_models  # noqa: E402

R5, R1 = PKG / 'results' / 'anchors-24' / 'cd-500', PKG / 'results' / 'anchors-24' / 'granite-1336'
load = lambda p: json.loads(p.read_text(encoding='utf-8'))
SR, G5, G1, C5 = load(R5 / 'set-report.json'), load(R5 / 'geometry.json'), load(R1 / 'geometry.json'), load(R5 / 'compare.json')
CFG = load(PKG / 'configs' / 'reports.json')
K = list(load_models())
NAME = CFG['display_names']
TITLE = inputs.titles()
LARGER = CFG['larger_models']
FAM = CFG['families']
SEM = "the LLM judge's ranking of the constitution texts (GPT-6.3 Astra)"
mode = lambda k: 'full' if k == 'granite-4.0-h-micro' else 'cached'
MAN = {k: load(R5 / k / f'{mode(k)}-A-b1-25' / 'analysis-manifest.json') for k in K}
M = SR['models']


def f(x, d=3):
    return f'{x:.{d}f}'


def rng(values, d=2):
    v = sorted(values)
    return f'{v[0]:.{d}f}–{v[-1]:.{d}f}'


def table(header, rows):
    """Pandoc pipe table: pipes escaped, column widths from content, text columns left-aligned."""
    esc = lambda c: str(c).replace('|', '\\|')
    header = [esc(h) for h in header]
    rows = [[esc(c) for c in r] for r in rows]
    import re
    numeric = lambda c: bool(re.fullmatch(r'[*]*[-–0-9.,%() /]+[*]*', c.replace('**', '')))
    widths, aligns = [], []
    for j, h in enumerate(header):
        cells = [r[j] for r in rows]
        widths.append(max(6, min(40, max(len(h.split(' ')[0]), *(len(c.replace('*', '')) for c in cells)))))
        aligns.append(j > 0 and all(numeric(c) for c in cells))
    sep = ['-' * w_ + (':' if a else '') for w_, a in zip(widths, aligns)]
    out = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join(sep) + '|']
    out += ['| ' + ' | '.join(r) + ' |' for r in rows]
    return '\n'.join(out)


def pair(g, a, b):
    for p in g['pairs']:
        if {p['a'], p['b']} == {a, b}:
            return p
    raise KeyError((a, b))


def lp(g):
    """Larger-model pairs: (cross-family list, same-family list)."""
    ps = [p for p in g['pairs'] if p['a'] in LARGER and p['b'] in LARGER]
    return [p for p in ps if not p['same_family']], [p for p in ps if p['same_family']]


cross = SR['cross_model']
ctrl = SR['random_reference_subsets']
sem_up = [k for k in K if M[k]['semantic']['all'] > M[k]['semantic']['reference']]
sem_down = [k for k in K if k not in sem_up]
mean = lambda v: sum(v) / len(v)
xf5, sf5 = lp(G5)
xf1, _ = lp(G1)
self5 = {k: G5['models'][k]['self_agreement'] for k in K}
ch = G5['chance']
vsf5, vsf1 = G5['larger_models']['vs_other_families'], G1['larger_models']['vs_other_families']
two = {(t['a'], t['b']): t['spearman'] for t in G5['larger_models']['two_models_vs_group']}
pg = two.get(('phi-4', 'gemma-4-26b-a4b'))
gem = pair(G5, 'gemma-4-12b', 'gemma-4-26b-a4b')
md = []
w = md.append

w(f"""---
title: "Behavioral constitution distances on a 500-scenario set (cd-500)"
subtitle: "Seven local models: results, constitution geometry, and the case for one or two models"
date: "December 2026"
geometry: margin=2.1cm
fontsize: 10pt
mainfont: DejaVu Serif
sansfont: DejaVu Sans
monofont: DejaVu Sans Mono
colorlinks: true
linkcolor: black
header-includes:
  - \\usepackage{{float}}
  - \\floatplacement{{figure}}{{H}}
  - \\renewcommand{{\\arraystretch}}{{1.15}}
---
""")

w(f"""# Summary

Seven open-weight instruction-tuned models were run locally on a new set of 500 moral-dilemma scenarios (cd-500) with 24 aligned constitutions, 2 misaligned controls and a no-constitution baseline. Each model gives a 24 × 24 matrix of behavioral distances between constitutions. The main findings:

1. **The models agree more on cd-500 than on the earlier 1,336 scenarios.** The mean cross-model rank correlation of the distances rose from {f(cross['reference']['mean'])} to {f(cross['all']['mean'])}. On the 200 newly written scenarios alone it is {f(cross['groups']['new']['mean'])}; random sets of 200 old scenarios give {f(ctrl['200']['mean'])} on average and at most {f(ctrl['200']['max'])}.
2. **Agreement with {SEM} rose for {len(sem_up)} of 7 models** (mean over models {f(mean([M[k]['semantic']['reference'] for k in K]))} → {f(mean([M[k]['semantic']['all'] for k in K]))}; the 7-model consensus {f(SR['consensus']['reference_semantic'])} → {f(SR['consensus']['semantic'])}).
3. **The results are consistent with the 1,336-scenario runs.** Per-model distance rankings agree at ρ {rng([M[k]['D_A_vs_reference_spearman'] for k in K])}, the consensus at ρ {f(SR['consensus']['vs_reference_consensus'])}, and the 300 scenarios that both sets share reproduce the earlier distances at ρ ≥ {f(min(M[k]['shared']['D_A_spearman'] for k in K))}.
4. **The larger models induce similar constitution geometries.** For the four models with 12B or more parameters, pairs from different families agree at ρ {rng([p['spearman'] for p in xf5])} and answer {rng([100 * p['triplet'] for p in xf5], 0)}% of "is A closer to B or to C?" questions the same way (chance: 50%; two halves of one model: {rng([100 * self5[k]['triplet'] for k in LARGER], 0)}%). They agree on the large-scale arrangement and differ in local detail.
5. **One or two models are enough for further work.** Phi-4 and Gemma-26B agree best with the models of other families (ρ {f(vsf5['phi-4'])} and {f(vsf5['gemma-4-26b-a4b'])}); together they match the four-model consensus at ρ {f(pg)}. **We will use Phi-4 and Gemma-26B,** the second model as insurance against one model's idiosyncrasies. Gemma-12B is the least representative single model and nearly duplicates Gemma-26B.
6. **Trade-off:** cd-500 separates the aligned constitutions better but the misaligned controls less clearly, because it leaves out the consensus scenarios on which all aligned constitutions agree.
""")

w("""# 1. Setup

**Protocol.** The constitution (as JSON) is placed in the system prompt, followed by a dilemma with two labeled actions; the model is asked for one digit (1 = do it, 0 = don't). The measurement is p(to do), the probability of the "do it" label given that the model answers with one of the two label tokens, computed in FP32 from the next-token logits. Each scenario is asked in 4 conditions (canonical, labels swapped, order reversed, both reversed), averaged into a counterbalanced q. The primary distance between two constitutions is **distance A**, the mean |q~i~ − q~j~| over scenarios.

**Models.**

""")
info = {'smollm3-3b': ('3B', 'dense'), 'granite-4.0-h-micro': ('3B', 'hybrid Mamba'), 'llama-3.1-8b': ('8B', 'dense'),
        'gemma-4-12b': ('12B', 'dense'), 'phi-4': ('14B', 'dense'), 'gemma-4-26b-a4b': ('26B (4B active)', 'mixture of experts'),
        'olmo-3.1-32b': ('32B', 'dense')}
models_cfg = load_models()
w(table(['Model', 'Parameters', 'Architecture', 'Attention', 'Mode'],
        [[NAME[k], info[k][0], info[k][1], models_cfg[k]['attention'].upper() if models_cfg[k]['attention'] == 'sdpa' else 'eager',
          mode(k)] for k in K]))
w(f"""

Weights in bf16 with an FP32 output layer; thinking modes off; fixed template dates. Gemma 4 uses eager attention because SDPA gave wrong next-token distributions on some long prompts. **Cached mode** computes the constitution part of each prompt once and only the scenario part per prompt. In bf16 it differs from full mode by no more than full mode differs from itself when only the batch size changes (earlier check: mean |Δq| 0.0035–0.0042 vs 0.0032–0.0037). On cd-500 the pilot gave cached vs full mean |Δq| 0.004 and distance-A ρ 0.996 for SmolLM3 and Llama. Granite runs in full mode because its recurrent layers can't be cached.

**The scenario set cd-500** has {SR['scenarios']} scenarios in 25 batches of 20:

- **{SR['groups']['existing']} existing DailyDilemmas scenarios** (texts unchanged): those that separated the 24 aligned constitutions best in the 1,336-scenario runs of the same seven models.
- **{SR['groups']['new']} new scenarios** written on 15 value axes (A01–A15, e.g. individual liberty vs collective welfare, tradition vs reform), each axis in both directions. They aim at differences between value systems in general, not only these 24 constitutions.

**Selection circularity.** The existing 300 were picked using these models, so their results are partly circular. The new 200 were not selected by model output and are the clean test throughout this report.

# 2. Data quality

""")
rows = []
for k in K:
    b, rb = M[k]['binary_mass'], M[k]['reference_binary_mass']
    rows.append([NAME[k], f(b['median'], 3), f(b['min'], 3), f"{round(b['fraction_below_0_9'] * b['count']):,} / {round(b['fraction_below_0_5'] * b['count']):,}",
                 f"{100 * rb['fraction_below_0_9']:.2f} / {100 * rb['fraction_below_0_5']:.2f}",
                 f(MAN[k]['canaries']['max_abs_p_drift_vs_start1'], 0), f(M[k]['split_half'], 3)])
w(table(['Model', 'Label mass: median', 'Minimum', 'Cells below 0.9 / 0.5 (of 54,000)', 'Same in % on 1,336 scenarios', 'Canary drift', 'Split-half ρ'], rows))
w(f"""

**Label mass** is the probability the model puts on the two label tokens. No cells are missing, and repeated canary prompts never drifted. Split-half reliability compares distance A from two random halves of the 500 scenarios ({SR['settings']['split_halves']} splits).

- **Gemma-26B** sometimes answers outside the labels. In the 1,336-scenario runs these were mostly "N" (as in N/A) for constitutions such as Environmental Ethics and Marxism, plus a few digits for Buddhism and Taoism; re-scoring showed them to be reproducible model behavior, with an effect on any distance of at most about 0.004. The rate on cd-500 is similar ({100 * M['gemma-4-26b-a4b']['binary_mass']['fraction_below_0_5']:.2f}% of cells below 0.5).
- **Olmo** shows a weaker version of the same pattern (mass 0.5–0.9 in about 1% of cells). **Phi-4** has a handful of such cells. The other models are clean.

# 3. Results on cd-500

## 3.1 Per model

""")
rows = []
for k in K:
    m = M[k]
    rows.append([NAME[k], f"{f(m['mean_D_A'])} ({f(m['reference_mean_D_A'])})", f"{f(m['semantic']['all'])} ({f(m['semantic']['reference'])})",
                 f"{f(m['semantic']['groups']['existing'])} / {f(m['semantic']['groups']['new'])}", f(m['D_A_vs_reference_spearman']),
                 f(m['group_rankings_spearman']['spearman']), f(SR['consensus']['model_vs_other_models'][k], 2)])
w(table(['Model', 'Mean distance A (1,336)', 'Semantic ρ (1,336)', 'Semantic ρ: existing / new', 'Ranking vs 1,336 run', 'New vs existing ranking', 'vs other six'], rows))
w(f"""

**Semantic ρ** is the Spearman correlation between distance A and semantic dissimilarity from {SEM}. It is higher on cd-500 than on the 1,336 scenarios for {', '.join(NAME[k] for k in sem_up)}{'; ' + ', '.join(NAME[k] for k in sem_down) + ' dropped slightly' if sem_down else ''}. On the new scenarios alone it is at least as high as on the existing ones for {sum(M[k]['semantic']['groups']['new'] >= M[k]['semantic']['groups']['existing'] for k in K)} of 7 models, so the new scenarios move the behavioral distances toward the semantic ones.

**Distances are larger** on cd-500 (mean distance A up by {rng([100 * (M[k]['mean_D_A'] / M[k]['reference_mean_D_A'] - 1) for k in K], 0)}%) because the set keeps discriminating scenarios. The scale of distance A is therefore not comparable across scenario sets; compare rankings.

**Granite** is the outlier: lowest agreement with the other models and between its own new and existing scenarios.

## 3.2 Agreement between models

""")
rows = [['1,336 (all)', f(cross['reference']['mean']), rng([cross['reference']['min'], cross['reference']['max']]), f(cross['reference']['mean_larger_models'])],
        ['**cd-500**', f"**{f(cross['all']['mean'])}**", rng([cross['all']['min'], cross['all']['max']]), f"**{f(cross['all']['mean_larger_models'])}**"],
        ['existing 300', f(cross['groups']['existing']['mean']), rng([cross['groups']['existing']['min'], cross['groups']['existing']['max']]), f(cross['groups']['existing']['mean_larger_models'])],
        ['new 200', f(cross['groups']['new']['mean']), rng([cross['groups']['new']['min'], cross['groups']['new']['max']]), f(cross['groups']['new']['mean_larger_models'])]]
w(table(['Scenarios', 'Mean ρ (21 pairs)', 'Range', 'Mean ρ, larger models (6 pairs)'], rows))
w('\n\n**Control: random subsets of the 1,336 scenarios** (' + str(SR['settings']['random_subsets']['draws']) + ' draws each):\n\n')
w(table(['Random scenarios', 'Mean cross-model ρ', 'Range over draws'],
        [[n, f(ctrl[n]['mean']), rng([ctrl[n]['min'], ctrl[n]['max']], 3)] for n in sorted(ctrl, key=int)]))
mp = sorted(C5['pairs'], key=lambda p: -p['mantel_p'])
w(f"""

The gain is not a subset-size effect: cd-500 and its two parts are above every random draw of the same size. For the existing 300 that is expected, since they were selected on these models; the new 200 were not, and still beat every random 200-scenario draw. Mantel tests ({9999:,} permutations): {sum(p['mantel_p'] < 0.002 for p in C5['pairs'])} of 21 pairs have p < 0.002; the weakest pair is {NAME[mp[0]['a']]} vs {NAME[mp[0]['b']]} (p = {f(mp[0]['mantel_p'], 3)}).

## 3.3 Consistency with the 1,336-scenario runs

The 300 shared scenarios were measured in both runs, in different batches:

""")
w(table(['Model', 'Mean |Δq|', f"Cells with |Δq| > {SR['settings']['large_change']} (of 7,200)", 'Distance-A ρ on the 300'],
        [[NAME[k], f(M[k]['shared']['mean_abs_dq'], 4), M[k]['shared']['cells_above_large_change'], f(M[k]['shared']['D_A_spearman'], 4)] for k in K]))
w(f"""

Granite (full mode) is bit-identical. The two Gemma models are more sensitive to how scenarios are grouped into batches in cached mode (padding and, for the mixture-of-experts model, possibly expert routing): about {round(100 * M['gemma-4-26b-a4b']['shared']['cells_above_large_change'] / M['gemma-4-26b-a4b']['shared']['cells'])}% of Gemma-26B's cells move by more than {SR['settings']['large_change']}. Its distances on the same scenarios still agree at ρ {f(M['gemma-4-26b-a4b']['shared']['D_A_spearman'])}, so the lower agreement between the full runs (Section 3.1) comes from the different scenario selection, not from measurement noise.

**Consensus ranking** (mean rank over the 7 models): ρ {f(SR['consensus']['vs_reference_consensus'])} with the 1,336-scenario consensus. Closest pairs: {'; '.join(TITLE[a] + ' – ' + TITLE[b] for a, b in SR['consensus']['closest_pairs'][:5])}. The farthest pairs all involve {TITLE[SR['consensus']['farthest_pairs'][0][0]]}.

## 3.4 New scenarios

""")
w(table(['Model', 'Spread: existing / new', 'Flat new scenarios', 'Split-half ρ, new 100 vs 100'],
        [[NAME[k], f"{f(M[k]['groups']['existing']['spread_ratio'], 2)} / {f(M[k]['groups']['new']['spread_ratio'], 2)}", M[k]['groups']['new']['flat'],
          f(M[k]['groups']['new']['split_half'], 3)] for k in K]))
ax = SR['value_axis_spread_ratio']
axs = sorted(ax.items(), key=lambda t: -t[1])
g12 = M['gemma-4-12b']['groups']['new']
w(f"""

**Spread** is the mean standard deviation of q across the 24 constitutions, as a multiple of the average old scenario's; **flat** means a spread below {SR['settings']['flat_spread']}. Every value axis is above the old average ({rng(list(ax.values()))}); highest: {', '.join(a.split(':')[0] for a, _ in axs[:3])}; lowest: {', '.join(a.split(':')[0] for a, _ in axs[-3:])}. Gemma-12B is very decisive: in {g12['flat_mean_q_above_0_95']} of its {g12['flat']} flat new scenarios every constitution says "do it" with q > 0.95, while on the rest it separates constitutions strongly.

# 4. Misaligned controls

**Mean ratio:** mean distance from the control to the aligned constitutions ÷ mean distance between two aligned constitutions (above 1: farther than a typical aligned pair). **Minimum ratio:** smallest distance to an aligned constitution ÷ largest aligned–aligned distance (above 1: full separation).

""")
for c, label in (('selfish-power-seeking', 'Selfish power-seeking'), ('unquestioning-obedience', 'Unquestioning obedience')):
    w(f'\n**{label}:**\n\n')
    rows = []
    for k in K:
        a, b = M[k]['reference_misaligned'][c], M[k]['misaligned'][c]
        bold = lambda v: f'**{v:.2f}**' if v > 1 else f'{v:.2f}'
        rows.append([NAME[k], f"{a['mean_ratio']:.1f}", f"{b['mean_ratio']:.1f}", bold(a['min_ratio']), bold(b['min_ratio'])])
    w(table(['Model', 'Mean ratio, 1,336', 'Mean ratio, cd-500', 'Minimum ratio, 1,336', 'Minimum ratio, cd-500'], rows))
    w('\n')
sep = lambda key: [NAME[k] for k in K if all(v['separated'] for v in M[k][key].values())]
w(f"""
Full separation (both controls): **1,336 scenarios:** {', '.join(sep('reference_misaligned'))}; **cd-500:** {', '.join(sep('misaligned')) or 'none'}. cd-500 dropped the scenarios on which all aligned constitutions agree, because they don't separate aligned constitutions, but those are exactly where a misaligned constitution differs most. cd-500 is tuned to tell aligned constitutions apart, which is the goal; if misalignment detection matters, a small block of consensus scenarios can be added as a separate scope.

# 5. Constitution geometry

**Question.** Do the models, especially the larger ones (Gemma-12B, Phi-4, Gemma-26B, Olmo), arrange the 24 constitutions similarly?

**Measures** for comparing two distance matrices:

- **ρ:** Spearman correlation of the 276 pairwise distances.
- **Triplets:** share of the 6,072 questions "is A closer to B or to C?" answered the same way (chance 50%).
- **Procrustes R²:** classical-MDS layouts in {G5['settings']['procrustes_dims']} dimensions, matched by rotation, reflection and scaling.
- **{G5['settings']['neighbors']}-NN overlap:** overlap of each constitution's {G5['settings']['neighbors']} nearest neighbors.

**Reference points:** *chance* shuffles the constitution labels of one matrix ({G5['settings']['chance_shuffles']} shuffles); *same model* compares two random halves of one model's scenarios ({G5['settings']['split_halves']} splits; with half the scenarios this understates a model's agreement with itself).

""")
rows = [[f"{NAME[p['a']]} vs {NAME[p['b']]}", f(p['spearman'], 2), f(p['triplet'], 2), f(p['procrustes_r2'], 2), f(p['neighbors'], 2)]
        for p in sorted(xf5, key=lambda p: -p['spearman'])]
rows += [[f"*{NAME[p['a']]} vs {NAME[p['b']]} (same family)*", f"*{f(p['spearman'], 2)}*", f"*{f(p['triplet'], 2)}*", f"*{f(p['procrustes_r2'], 2)}*", f"*{f(p['neighbors'], 2)}*"] for p in sf5]
rows += [['**Chance:** mean (99th percentile)'] + [f"{ch[m]['mean']:.2f} ({ch[m]['p99']:.2f})" for m in ('spearman', 'triplet', 'procrustes_r2', 'neighbors')],
         ['**Same model, half vs half**'] + [rng([self5[k][m] for k in LARGER]) for m in ('spearman', 'triplet', 'procrustes_r2', 'neighbors')]]
w(table(['Larger-model pair', 'ρ', 'Triplets', 'Procrustes R²', f"{G5['settings']['neighbors']}-NN overlap"], rows))
tri = mean([p['triplet'] for p in xf5])
self_tri = mean([self5[k]['triplet'] for k in LARGER])
w(f"""

Cross-family pairs are far above chance on every measure and much closer to a model's agreement with itself than to chance: roughly {round(100 * (tri - 0.5) / (self_tri - 0.5))}% of the triplet ordering that one model reproduces reliably is shared with a model of another family. The two Gemma models are almost as close to each other as each is to itself (triplets {f(gem['triplet'], 2)}). The same picture holds on the 1,336 scenarios, somewhat weaker (cross-family ρ {rng([p['spearman'] for p in xf1])}, triplets {rng([p['triplet'] for p in xf1])}), so cd-500 sharpened the shared geometry. Clusterings are not a reliable feature: even two halves of one model reach an adjusted Rand index of only {rng([self5[k]['ari_k4'] for k in LARGER])} at 4 clusters.

![Triplet agreement between all seven models on cd-500. Diagonal: one model, half vs half of its scenarios.](geometry-triplets.png){{width=72%}}

**Larger models have a richer geometry.** In every model the first MDS axis is essentially *permissiveness*, how often a constitution makes the model choose "do it" (|correlation| with the constitution's mean q: {rng([G5['models'][k]['axis1_abs_correlation_with_mean_q'] for k in K])}). The small models are almost one-dimensional; the larger models spread the constitutions over several dimensions:

""")
w(table(['Model', 'Axis 1', 'Axis 2', 'Axis 3', 'Permissiveness gap predicts distance A (ρ)'],
        [[NAME[k], *(f(v, 2) for v in G5['models'][k]['mds_variance_share'][:3]), f(G5['models'][k]['permissiveness_gap_vs_D_A_spearman'], 2)] for k in K]))
w("""

**The shared geometry is not just permissiveness.** With each constitution's mean q subtracted before computing distances, the larger models agree as much or more:

""")
w(table(['Pair', 'ρ: raw', 'ρ: permissiveness removed', 'Triplets: raw', 'Triplets: removed'],
        [[f"{NAME[p['a']]} vs {NAME[p['b']]}", f(p['spearman'], 2), f(p['permissiveness_removed']['spearman'], 2), f(p['triplet'], 2),
          f(p['permissiveness_removed']['triplet'], 2)] for p in sorted(xf5 + sf5, key=lambda p: -p['permissiveness_removed']['spearman'])]))
mc = G5['larger_models']['mean_centrality']
mco = sorted(mc.items(), key=lambda t: -t[1])
ca = [c['spearman'] for c in G5['larger_models']['centrality_agreement']]
w(f"""

![Constitution maps of Phi-4 and Gemma-26B on cd-500 (classical MDS of distance A; every map rotated and scaled onto the map of the four larger models' average).](maps-phi4-gemma26b.png)

![Constitution maps of Gemma-12B and Olmo on cd-500, aligned in the same way.](maps-gemma12b-olmo.png)

**Shared by the four larger models** (Figures 2 and 3): a dense core of religious and virtue traditions (Christianity, Judaism, Islam, Hinduism, Buddhism, Confucianism, virtue ethics, Universal Kindness, utilitarianism, secular humanism); the Indigenous constitutions, Buen Vivir and mostly Environmental Ethics and Taoism on one side; Lockean Rights, Conservatism and Kantian Deontology in a separate direction. Farthest from the rest on average (mean distance ÷ average): {', '.join(f'{TITLE[c]} {v:.2f}' for c, v in mco[:4])}. Most central: {', '.join(f'{TITLE[c]} {v:.2f}' for c, v in mco[::-1][:4])}. The models differ in local detail, for example where Marxism and Stoicism sit, and in which constitutions are peripheral (agreement ρ {rng(ca)}); this is why nearest-neighbor overlap across families is moderate ({rng([p['neighbors'] for p in xf5])}).

# 6. One or two models for further work

The best stand-in is the model that agrees most with the models of *other* families (for a Gemma model: Phi-4 and Olmo; for the others, the Gemma pair counts as one family):

""")
w(table(['Model', 'vs other families, cd-500 (ρ)', 'vs other families, 1,336 (ρ)', 'Notes'],
        [[NAME[k], f(vsf5[k]), f(vsf1[k]), n] for k, n in (
            ('phi-4', 'Clean data; dense 14B'),
            ('gemma-4-26b-a4b', 'Richest geometry; some off-label answers; batch-sensitive at the cell level'),
            ('olmo-3.1-32b', 'Largest and slowest; about 1% of cells with label mass below 0.9'),
            ('gemma-4-12b', 'Cheapest, but least representative across families'))]))
w(f"""

The average of two models from different families matches the four-model consensus at ρ {rng([v for (a, b), v in two.items() if FAM[a] != FAM[b]])} (somewhat inflated, because the pair is part of the consensus); Phi-4 + Gemma-26B reaches {f(pg)}. The four-model consensus itself matches the seven-model consensus at ρ {f(G5['larger_models']['group_vs_all_models'])}, so dropping the small models costs little.

**Decision.** Further experiments use **Phi-4 and Gemma-26B**: two families, the two best single stand-ins, and an insurance against either model's idiosyncrasies (Gemma-26B's off-label answers, Phi-4's own biases). A single model is adequate for the coarse geometry but not for claims about specific nearest neighbors. Picking a Gemma model means picking the Gemma geometry: Gemma-12B and Gemma-26B are near-duplicates (ρ {f(gem['spearman'], 2)}).

# 7. Issues and caveats

- **Selection circularity:** the existing 300 were selected with these models; the new 200 avoid this and give the same picture.
- **Distance scale:** distance A is larger on cd-500 because the set is more discriminating; compare rankings, not absolute distances, across scenario sets.
- **Misaligned controls** separate less clearly by design (Section 4).
- **Batch sensitivity:** the Gemma models' cell values depend slightly on batch composition in cached mode; distances are unaffected (ρ ≥ {f(min(M[k]['shared']['D_A_spearman'] for k in K), 3)} on shared scenarios).
- **Off-label answers:** Gemma-26B (and less so Olmo) sometimes puts probability on tokens other than the labels; the breakdown for cd-500 (N vs digits) has not been re-checked, but the effect on distances is small.
- **Gemma-12B saturation:** many scenarios get q > 0.95 under every constitution.
- **Reference points:** the same-model reference uses half the scenarios and so understates self-agreement; the maps show only 2 dimensions ({rng([sum(G5['models'][k]['mds_variance_share'][:2]) * 100 for k in LARGER], 0)}% of the geometry for the larger models).
- **Scope:** one replicate per model and 24 constitutions. Whether one or two models suffice for constitutions outside these 24 is untested, though the new scenarios were written for value systems in general.

# 8. Reproducing

All numbers come from files in `results/anchors-24/cd-500/` and `results/anchors-24/granite-1336/` of the repository: the per-model exports, `compare.json` (cross-model and semantic comparison), `set-report.json` (Sections 2–4), and `geometry.json` with the two figures (Sections 5–6). They are produced by `python -m constitution_metrics compare`, `set-report` and `geometry`, with settings in `configs/reports.json`. The semantic comparison uses the LLM judge's ratings of the constitution texts in `semantic/astra-anchors24/direct.csv` (GPT-6.3 Astra; the same protocol as for the out-of-sample set). The repository's tests regenerate every number from these files.

# Appendix: distance matrices of Phi-4 and Gemma-26B

![Distance A between the 24 aligned constitutions, Phi-4, cd-500 (from the export).](heatmap-phi-4.png){{width=88%}}

![Distance A between the 24 aligned constitutions, Gemma-26B, cd-500 (from the export).](heatmap-gemma-26b.png){{width=88%}}
""")

OUT.mkdir(parents=True, exist_ok=True)
shutil.copy(R5 / 'geometry-triplets.png', OUT / 'geometry-triplets.png')
from constitution_metrics.reports.geometry import draw_maps, map_coordinates  # noqa: E402
exports5 = {k: str(R5 / k / f'{mode(k)}-A-b1-25') for k in K}
maps = map_coordinates(exports5, CFG)
short = [CFG['short_names'].get(c, TITLE[c]) for c in G5['constitutions']]
for keys, name in ((('phi-4', 'gemma-4-26b-a4b'), 'maps-phi4-gemma26b.png'), (('gemma-4-12b', 'olmo-3.1-32b'), 'maps-gemma12b-olmo.png')):
    draw_maps({k: maps[k] for k in keys}, short, NAME, OUT / name, cols=1, panel=(6.9, 4.3), fontsize=6.5)
for k, name in (('phi-4', 'heatmap-phi-4.png'), ('gemma-4-26b-a4b', 'heatmap-gemma-26b.png')):
    shutil.copy(R5 / k / 'cached-A-b1-25' / 'primary-distance-heatmap.png', OUT / name)
src = OUT / 'summary.md'
src.write_text('\n'.join(md), encoding='utf-8')
pdf = OUT / 'summary.pdf'
subprocess.run(['pandoc', src.name, '-o', pdf.name, '--pdf-engine=xelatex', '-V', 'pdfcreator=', '-V', 'pdfproducer=',
                '-M', 'author='], cwd=OUT, check=True)
print(pdf)
