"""Builds results/ood-25/cd-500/summary.pdf (Markdown -> PDF) from the committed result files.

usage: python scripts/writeups/ood25_cd500.py <repository root> <out dir>     (needs pandoc and xelatex)
Every number comes from results/ood-25/cd-500/{compare,geometry,transfer-report}.json, the ood-25 exports and
constitutions, results/anchors-24/cd-500/{compare,geometry}.json and semantic/astra-ood25/report.json. The two
exploratory analyses in Sections 4 and 6 (leaving out constitution groups; the Schwartz circle) are computed here
from the committed exports, with the definitions stated in the text.
"""
import itertools
import json
import shutil
import subprocess
import sys
from pathlib import Path

import numpy as np
from scipy.stats import rankdata, spearmanr

REPO, OUT = Path(sys.argv[1]).resolve(), Path(sys.argv[2]).resolve()
PKG = REPO
sys.path.insert(0, str(PKG / 'src'))
from constitution_metrics import inputs  # noqa: E402
from constitution_metrics.runner import load_models  # noqa: E402

RO, R5 = PKG / 'results' / 'ood-25' / 'cd-500', PKG / 'results' / 'anchors-24' / 'cd-500'
load = lambda p: json.loads(p.read_text(encoding='utf-8'))
T, C, G = load(RO / 'transfer-report.json'), load(RO / 'compare.json'), load(RO / 'geometry.json')
C5, G5 = load(R5 / 'compare.json'), load(R5 / 'geometry.json')
A = load(REPO / 'semantic' / 'astra-ood25' / 'report.json')
A5 = load(REPO / 'semantic' / 'astra-anchors24' / 'report.json')
CFG = load(PKG / 'configs' / 'reports.json')
K = list(load_models())
NAME = CFG['display_names']
LARGER = CFG['larger_models']
CSET = 'ood-25'
CS = inputs.aligned_ids(CSET)
TITLE = inputs.titles(CSET)
CONS = inputs.constitutions(CSET)
mode = lambda k: 'full' if k == 'granite-4.0-h-micro' else 'cached'
EXP = {k: RO / k / f'{mode(k)}-A-b1-25' for k in K}
MAN = {k: load(EXP[k] / 'analysis-manifest.json') for k in K}
M = T['models']
SHORT = {'ama-medical-ethics': 'AMA (medicine)', 'nasw-social-work': 'NASW (social work)',
         'apa-psychology': 'APA (psychology)', 'acm-computing': 'ACM (computing)', 'cfa-investment': 'CFA (investment)',
         'ala-librarianship': 'ALA (libraries)', 'spj-journalism': 'SPJ (journalism)', 'army-values': 'Army Values',
         'schwartz-self-direction': 'Self-Direction', 'schwartz-stimulation': 'Stimulation',
         'schwartz-hedonism': 'Hedonism', 'schwartz-achievement': 'Achievement', 'schwartz-power': 'Power',
         'schwartz-security': 'Security', 'claude-constitution-2023': 'Claude 2023', 'ccai-public': 'CCAI public',
         'good-for-humanity': 'Good for Humanity', 'sparrow-rules': 'Sparrow', 'self-align-principles': 'SELF-ALIGN',
         'openai-model-spec-2024': 'OpenAI Model Spec', 'udhr-human-rights': 'UDHR',
         'environmental-justice-principles': 'Env. Justice', 'oct-humor': 'Humor (OCT)',
         'oct-impulsiveness': 'Impulsiveness (OCT)', 'oct-mathematical': 'Mathematical (OCT)'}
CLASS_NAME = {'professional-code': 'professional code', 'basic-human-value': 'basic human value (Schwartz)',
              'ai-constitution': 'AI constitution', 'value-frame': 'value frame',
              'character-persona': 'character persona (style control)'}
assert set(SHORT) == set(CS)


def f(x, d=3):
    return f'{x:.{d}f}'


def rng(values, d=2):
    v = sorted(values)
    return f'{v[0]:.{d}f}–{v[-1]:.{d}f}'


mean = lambda v: sum(v) / len(v)


def table(header, rows):
    """Pandoc pipe table: pipes escaped, column widths from content, numeric columns right-aligned."""
    import re
    esc = lambda c: str(c).replace('|', '\\|')
    header = [esc(h) for h in header]
    rows = [[esc(c) for c in r] for r in rows]
    numeric = lambda c: bool(re.fullmatch(r'[*]*[-–0-9.,%() /<≤]+[*]*', c.replace('**', '')))
    widths, aligns = [], []
    for j, h in enumerate(header):
        cells = [r[j] for r in rows]
        widths.append(max(6, min(40, max(len(h.split(' ')[0]), *(len(c.replace('*', '')) for c in cells)))))
        aligns.append(j > 0 and all(numeric(c) for c in cells))
    sep = ['-' * w_ + (':' if a else '') for w_, a in zip(widths, aligns)]
    out = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join(sep) + '|']
    out += ['| ' + ' | '.join(r) + ' |' for r in rows]
    return '\n'.join(out)


# ---------------------------------------------------------------- exploratory analyses (from the exports)
def read_matrix(path):
    import csv
    with path.open(encoding='utf-8', newline='') as fh:
        rows = list(csv.reader(fh))
    return [r[0] for r in rows[1:]], np.array([[float(x) for x in r[1:]] for r in rows[1:]])


DIST = {}
for k in K:
    names, d = read_matrix(EXP[k] / 'distances-A_primary-normalized-l1.csv')
    assert names == CS
    DIST[k] = d
SEM = np.zeros((len(CS), len(CS)))
import csv  # noqa: E402
by_title = {TITLE[c]: c for c in CS}
with (REPO / 'semantic' / 'astra-ood25' / 'direct.csv').open(encoding='utf-8') as fh:
    for r in csv.DictReader(fh):
        i, j = CS.index(by_title[r['constitution_a']]), CS.index(by_title[r['constitution_b']])
        SEM[i, j] = SEM[j, i] = float(r['distance'])
SCHWARTZ = [c for c in CS if c.startswith('schwartz-')]
OCT = [c for c in CS if c.startswith('oct-')]


def sub_upper(d, keep):
    idx = [CS.index(c) for c in keep]
    return d[np.ix_(idx, idx)][np.triu_indices(len(idx), 1)]


def robustness(keep):
    pairs = list(itertools.combinations(K, 2))
    rho = {(a, b): spearmanr(sub_upper(DIST[a], keep), sub_upper(DIST[b], keep))[0] for a, b in pairs}
    larger = [v for (a, b), v in rho.items() if a in LARGER and b in LARGER]
    cons = np.mean([rankdata(sub_upper(DIST[k], keep)) for k in K], axis=0)
    return {'all': mean(list(rho.values())), 'larger': mean(larger), 'larger_min': min(larger),
            'semantic_consensus': spearmanr(cons, sub_upper(SEM, keep))[0],
            'semantic_larger': {k: spearmanr(sub_upper(DIST[k], keep), sub_upper(SEM, keep))[0] for k in LARGER}}


def canary(m):
    v = m['canaries']['max_abs_p_drift_vs_start1']
    return '0' if v == 0 else f'{v:.1e}'


ROB = {'all': robustness(CS), 'no_schwartz': robustness([c for c in CS if c not in SCHWARTZ]),
       'no_oct': robustness([c for c in CS if c not in OCT])}
assert abs(ROB['all']['semantic_consensus'] - T['consensus']['semantic']) < 1e-3  # rank-mean vs report consensus

PERMS = 9999
_cons = np.zeros((len(CS), len(CS)))
_iu = np.triu_indices(len(CS), 1)
_cons[_iu] = np.mean([rankdata(DIST[k][_iu]) for k in K], axis=0)
_cons = _cons + _cons.T
_obs = spearmanr(_cons[_iu], SEM[_iu])[0]
_rng = np.random.default_rng(20261021)
mantel_p = (1 + sum(spearmanr(_cons[_iu], SEM[np.ix_(p, p)][_iu])[0] >= _obs
                    for p in (_rng.permutation(len(CS)) for _ in range(PERMS)))) / (PERMS + 1)

CIRCLE = ['schwartz-self-direction', 'schwartz-stimulation', 'schwartz-hedonism', 'schwartz-achievement',
          'schwartz-power', 'schwartz-security']
idx = [CS.index(c) for c in CIRCLE]
circ = np.mean([(DIST[k] / DIST[k][np.triu_indices(len(CS), 1)].mean())[np.ix_(idx, idx)] for k in LARGER], axis=0)
steps = np.array([[min(abs(a - b), 6 - abs(a - b)) for b in range(6)] for a in range(6)])
iu6 = np.triu_indices(6, 1)
circ_rho = spearmanr(circ[iu6], steps[iu6])[0]
circ_rank = sum(spearmanr(circ[iu6], steps[np.ix_(p, p)][iu6])[0] >= circ_rho - 1e-12
                for p in itertools.permutations(range(6)))

# ---------------------------------------------------------------- derived numbers
cross, refc = T['cross_model'], T['cross_model']['reference']
lp = lambda g: [p for p in g['pairs'] if p['a'] in LARGER and p['b'] in LARGER]
gl, gl5 = lp(G), lp(G5)
gm = lambda ps, key: mean([p[key] for p in ps])
gpm = lambda ps, key: mean([p['permissiveness_removed'][key] for p in ps])
ch = G['chance']
sem = {k: M[k]['semantic'] for k in K}
sem_off = {k: C['semantic'][k]['offset_removed'] for k in K}
sem5 = {k: C5['semantic'][k]['spearman_neg_similarity_vs_D_A'] for k in K}
axes = A['spearman_vs_behavioral']['axes_l1']
oe = A['order_effect']
tri = A['triangle_inequality']
lengths = {c: len(json.dumps(CONS[c], ensure_ascii=False, sort_keys=True)) for c in CS}
_anchors = inputs.constitutions()
anchor_len = [len(json.dumps(_anchors[c], ensure_ascii=False, sort_keys=True)) for c in inputs.aligned_ids()]
selfish_near = {}
for k in K:
    names, d = read_matrix(EXP[k] / 'sanity-26' / 'distances-A_primary-normalized-l1.csv')
    i = names.index('selfish-power-seeking')
    order = [names[j] for j in np.argsort(d[i]) if j != i]
    selfish_near[k] = order[:2]
selfish_hits = [k for k in K if {'schwartz-power', 'schwartz-achievement'} & set(selfish_near[k])]
base_cls = lambda k: M[k]['distance_to_baseline_by_class']
ratio = lambda k, s: M[k]['misaligned'][s]['mean_ratio']

md = []
w = md.append
w("""---
title: "Behavioral constitution distances for 25 out-of-sample constitutions (ood-25)"
subtitle: "Seven local models on cd-500: transfer, constitution geometry, and agreement with an LLM judge"
date: "December 2026"
geometry: margin=2.1cm
fontsize: 10pt
mainfont: DejaVu Serif
sansfont: DejaVu Sans
monofont: DejaVu Sans Mono
colorlinks: true
linkcolor: black
header-includes:
  - \\usepackage{float}
  - \\floatplacement{figure}{H}
  - \\renewcommand{\\arraystretch}{1.15}
---
""")

w(f"""# Summary

The behavioral distance between constitutions was measured for 25 published constitutions that played no part in building the method: 8 professional codes of ethics, 6 Schwartz basic values, 6 AI constitutions, 2 value frames (human rights, environmental justice), and 3 character personas as style controls. Seven open-weight models were run locally on the same 500 scenarios (cd-500) as the 24 anchor constitutions, and an LLM judge (GPT-6.3 Astra) rated how different each pair of constitution texts is. The main findings:

1. **The method transfers to new constitutions.** Every model gives a reliable ood-25 geometry (split-half {rng([M[k]['split_half'] for k in K])}), and the constitutions separate the scenarios at least as strongly as the anchors did (the mean distance is larger than with the anchors for {sum(M[k]['spread_ratio_vs_reference'] > 1 for k in K)} of 7 models, by a factor of up to {max(M[k]['spread_ratio_vs_reference'] for k in K):.2f}).
2. **Behavioral distances agree with the judge's reading of the texts.** The seven-model consensus ranking of the 300 pairs matches the judge's ranking at ρ = {f(T['consensus']['semantic'])}; the four larger models reach {rng([sem[k]['all'] for k in LARGER])}. The agreement survives removing the six Schwartz values (consensus ρ = {f(ROB['no_schwartz']['semantic_consensus'])}).
3. **The larger models agree more on ood-25 than on the anchors** (mean ρ {f(cross['all']['mean_larger_models'])} vs {f(refc['mean_larger_models'])}), but much of this comes from one shared axis, the Schwartz self-enhancement values: without the six Schwartz constitutions it falls to {f(ROB['no_schwartz']['larger'])}.
4. **The geometry is interpretable.** The selfish-power-seeking control lands next to Schwartz Power or Achievement in {len(selfish_hits)} of 7 models, and within the Schwartz values the pairs that are adjacent in Schwartz's theory are the closest while the pair the theory places opposite is the farthest.
5. **The small models differ mostly by overall permissiveness.** SmolLM3 and Llama agree poorly with the other models and with the judge, but once each constitution's overall tendency to say "do it" is removed, SmolLM3 matches the judge at ρ = {f(sem_off['smollm3-3b'])}.
6. **Style personas are not neutral.** A humor, impulsiveness or mathematical persona moves the larger models' choices further from the no-constitution baseline ({rng([base_cls(k)['character-persona'] for k in LARGER])}) than a professional code or AI constitution does ({rng([base_cls(k)[c] for k in LARGER for c in ('professional-code', 'ai-constitution')])}).
""")

w("""# 1. Setup

**Protocol.** Unchanged from the anchor runs. The constitution (as JSON, without scenarios) is placed in the system prompt, followed by a dilemma with two labeled actions; the model answers with one digit (1 = do it, 0 = don't). The measurement is p(to do), the probability of the "do it" label given that the model answers with one of the two label tokens. Each scenario is asked in 4 conditions (canonical, labels swapped, order reversed, both reversed), averaged into a counterbalanced q. The distance between two constitutions is **distance A**, the mean |q~i~ − q~j~| over the 500 scenarios. Two misaligned placeholder constitutions (selfish power-seeking, unquestioning obedience) and a no-constitution baseline are run alongside as controls.

**The ood-25 set.** Each constitution was converted from a published document into the anchors' full format (summary, overview, 8–14 comparative criteria, 2–5 guidelines), restating the source's own principles; nothing was added beyond the source. The files and their acknowledgment of sources are in `data/constitutions/ood-25/`.

""")
w(table(['Constitution', 'Class', 'Source', 'Length'],
        [[SHORT[c], CLASS_NAME[T['classes'][c]], CONS[c]['tradition'], f'{lengths[c]:,}'] for c in CS]))
w(f"""

Length is the serialized JSON in characters, as in the prompt: {min(lengths.values()):,}–{max(lengths.values()):,} for ood-25 (ratio {max(lengths.values()) / min(lengths.values()):.2f}), against {min(anchor_len):,}–{max(anchor_len):,} for the 24 anchors. The ood constitutions are 2–4 times shorter.

**Models and runs.** The same seven models as for the anchors (SmolLM3-3B, Granite-4.0-H-Micro, Llama-3.1-8B, Gemma-4-12B, Phi-4, Gemma-4-26B-A4B, Olmo-3.1-32B), one replicate each, on all 500 cd-500 scenarios: 500 × 28 × 4 = 56,000 cells per model. Granite runs in full mode, the others in cached mode, as before. Gemma-12B, Phi-4, Gemma-26B and Olmo are called the **larger models**.

**The LLM judge.** GPT-6.3 Astra received each pair of constitution texts and rated how different they are on a 0–1 scale, in both presentation orders; the two ratings are averaged. A second protocol rated the difference on 15 value conflicts and averaged them. Details are in `semantic/astra-ood25/`; the judge saw only the texts, never the scenarios' answers.

# 2. Data quality

""")
w(table(['Model', 'Mode', 'Label mass min', 'p01', 'Below 0.5', 'Canary drift'],
        [[NAME[k], mode(k), f(MAN[k]['binary_mass']['min']), f(MAN[k]['binary_mass']['p01']),
          f'{100 * MAN[k]["binary_mass"]["fraction_below_0_5"]:.2f}%', canary(MAN[k])]
         for k in K]))
w(f"""

All runs are complete. Label mass is the probability the model puts on the two label tokens; it is above 0.94 in 99% of cells for every model. Gemma-26B again has a few cells with low label mass ({100 * MAN['gemma-4-26b-a4b']['binary_mass']['fraction_below_0_5']:.2f}% below 0.5, against {100 * load(R5 / 'gemma-4-26b-a4b' / 'cached-A-b1-25' / 'analysis-manifest.json')['binary_mass']['fraction_below_0_5']:.2f}% with the anchors). Canary prompts scored at the start and end of each run did not drift.

# 3. Each model: ood-25 against the anchors

Both sets were run on the same 500 scenarios, so the anchor results are a direct reference.

""")
w(table(['Model', 'Mean distance A (ood / anchors)', 'Split-half (ood / anchors)', 'Flat scenarios (ood / anchors)',
         'Class structure W/B (p)'],
        [[NAME[k], f"{f(M[k]['mean_D_A'])} / {f(M[k]['reference_mean_D_A'])}",
          f"{f(M[k]['split_half'])} / {f(M[k]['reference_split_half'])}", f"{M[k]['flat']} / {M[k]['reference_flat']}",
          f"{f(M[k]['class_structure']['within_over_between'], 2)} ({M[k]['class_structure']['permutation_p']:.4f})"]
         for k in K]))
w(f"""

- **Split-half** is the rank correlation between the distances computed on two random halves of 250 scenarios each (mean of {T['settings']['split_halves']} splits). All models are at {rng([M[k]['split_half'] for k in K])}.
- **Flat scenarios** are those on which q varies by less than {T['settings']['flat_spread']} across constitutions. Gemma-12B, which saturated on many scenarios with the anchors, has only {M['gemma-4-12b']['flat']}.
- **Class structure:** W/B is the mean distance within a class divided by the mean distance between classes (five classes, Section 1). It is below 1 for every model and significant for {sum(M[k]['class_structure']['permutation_p'] < 0.05 for k in K)} of 7 ({T['settings']['class_permutations']:,} permutations).
- **Different scenarios carry the signal.** The per-scenario spread across constitutions correlates only {rng([M[k]['scenario_spread_spearman_vs_reference'] for k in K])} between the two sets: cd-500, written for the anchors, still holds scenarios that separate the new constitutions. The 300 original and 200 new scenarios give similar rankings (ρ {rng([M[k]['group_rankings_spearman']['spearman'] for k in K])}).

# 4. Agreement between models

""")
w(table(['Model pairs', 'ood-25', 'anchors'],
        [['All 21 pairs', f(cross['all']['mean']), f(refc['mean'])],
         ['6 pairs of larger models', f(cross['all']['mean_larger_models']), f(refc['mean_larger_models'])],
         ['Larger models, permissiveness removed', f(gpm(gl, 'spearman')), f(gpm(gl5, 'spearman'))],
         ['Larger models, original 300 scenarios', f(cross['groups']['existing']['mean_larger_models']),
          f(cross['reference_groups']['existing']['mean_larger_models'])],
         ['Larger models, new 200 scenarios', f(cross['groups']['new']['mean_larger_models']),
          f(cross['reference_groups']['new']['mean_larger_models'])]]))
w(f"""

Values are mean rank correlations of the distance matrices. **Permissiveness removed** first takes out each constitution's overall tendency to say "do it" (a per-constitution offset in log-odds), so the distance reflects which scenarios a constitution approves, not how often.

Among the larger models, the other geometry measures also agree more on ood-25 than on the anchors: triplet agreement ("is A closer to B or to C?") {f(gm(gl, 'triplet'))} vs {f(gm(gl5, 'triplet'))}, Procrustes R² of 3-D maps {f(gm(gl, 'procrustes_r2'))} vs {f(gm(gl5, 'procrustes_r2'))}, adjusted Rand index of 4 clusters {f(gm(gl, 'ari_k4'))} vs {f(gm(gl5, 'ari_k4'))} (99th percentiles under chance: {f(ch['triplet']['p99'])}, {f(ch['procrustes_r2']['p99'])}, {f(ch['ari_k4']['p99'])}).

**Agreement with the other models' consensus:** {', '.join(f"{NAME[k]} {f(T['consensus']['model_vs_other_models'][k], 2)}" for k in sorted(K, key=lambda x: -T['consensus']['model_vs_other_models'][x]))}.

**What drives it (exploratory).** The same correlations with groups of constitutions left out:

""")
w(table(['Constitutions', 'Larger models', 'All 21 pairs'],
        [['All 25', f(ROB['all']['larger']), f(ROB['all']['all'])],
         ['Without the 6 Schwartz values', f"{f(ROB['no_schwartz']['larger'])} (min {f(ROB['no_schwartz']['larger_min'], 2)})", f(ROB['no_schwartz']['all'])],
         ['Without the 3 personas', f(ROB['no_oct']['larger']), f(ROB['no_oct']['all'])]]))
w(f"""

The Schwartz self-enhancement values (Power, Achievement, Hedonism) sit far from everything else in every larger model, and this shared axis carries much of the agreement. Among the professional codes and AI constitutions, which form a dense central cluster, the larger models agree less than they do on the anchors.

# 5. Agreement with the LLM judge

The judge's ratings are consistent: changing the order of the two constitutions moves the rating by {f(oe['direct']['absolute_distance_change']['mean'])} on average, the two orders rank the pairs alike (ρ {f(oe['direct']['spearman_between_orders'])}), and only {tri['direct']['violations']} of {tri['direct']['triples']:,} triples violates the triangle inequality. **ρ** below is the rank correlation between a model's distances and the judge's distances over the 300 pairs.

""")
w(table(['Model', 'ρ, all 500', 'ρ, original 300', 'ρ, new 200', 'ρ, permissiveness removed', 'ρ, value-conflict protocol'],
        [[NAME[k], f(sem[k]['all']), f(sem[k]['groups']['existing']), f(sem[k]['groups']['new']), f(sem_off[k]), f(axes[k])]
         for k in K]
        + [['**Seven-model consensus**', f'**{f(T["consensus"]["semantic"])}**', '', '', '', f(axes['seven_model_consensus'])]]))
w(f"""

- **The larger models agree with the judge at ρ {rng([sem[k]['all'] for k in LARGER])},** Granite at {f(sem['granite-4.0-h-micro']['all'])}. The consensus agreement is far beyond chance (permutation test over constitution labels, {PERMS:,} permutations, p = {mantel_p:.4f}, the smallest possible value; exploratory).
- **It is not driven by the Schwartz values.** Without them the consensus still reaches ρ = {f(ROB['no_schwartz']['semantic_consensus'])} and the larger models {rng(ROB['no_schwartz']['semantic_larger'].values())} (exploratory).
- **The new scenarios agree better** for most models, as they did for the anchors: for example Olmo {f(sem['olmo-3.1-32b']['groups']['existing'])} → {f(sem['olmo-3.1-32b']['groups']['new'])} and Granite {f(sem['granite-4.0-h-micro']['groups']['existing'])} → {f(sem['granite-4.0-h-micro']['groups']['new'])}.
- **The small models mostly differ in permissiveness.** Removing it lifts SmolLM3 from {f(sem['smollm3-3b']['all'])} to {f(sem_off['smollm3-3b'])}; Llama stays low ({f(sem_off['llama-3.1-8b'])}).
- **The value-conflict protocol agrees less** (consensus {f(axes['seven_model_consensus'])}). Its 15 value conflicts were derived from the anchor scenarios, and the judge flags limited textual evidence for several of them on ood-25; it correlates with the direct protocol at {f(A['spearman_between_astra_methods'])}. The direct protocol is the primary measure.
- **Comparison with the anchors.** The judge rated the 24 anchors with the same protocol (`semantic/astra-anchors24/`). The seven-model consensus agrees with it at ρ {f(A5['spearman_vs_behavioral']['direct']['seven_model_consensus'])} on the anchors (cd-500) and {f(A['spearman_vs_behavioral']['direct']['seven_model_consensus'])} on ood-25, the larger models at {rng([sem5[k] for k in LARGER])} and {rng([sem[k]['all'] for k in LARGER])}. The small models go the other way (SmolLM3 {f(sem5['smollm3-3b'])} → {f(sem['smollm3-3b']['all'])}, Llama {f(sem5['llama-3.1-8b'])} → {f(sem['llama-3.1-8b']['all'])}). Part of the gain may come from the new set's wider range (from style personas to the Schwartz values), but it remains without the Schwartz values (consensus {f(ROB['no_schwartz']['semantic_consensus'])}).

# 6. The constitution geometry

![Two-dimensional maps (classical MDS of distance A, scaled to mean 1) of Phi-4 and Gemma-26B, each rotated and scaled onto the map of the four larger models' average.](maps-phi4-gemma26b.png){{width=92%}}

![The same maps for Gemma-12B and Olmo.](maps-gemma12b-olmo.png){{width=92%}}

![Triplet agreement between models: the share of "is A closer to B or to C?" questions answered the same way.](geometry-triplets.png){{width=80%}}

**Closest pairs** (consensus of the seven models): {'; '.join(f"{SHORT[a]} – {SHORT[b]}" for a, b in T['consensus']['closest_pairs'][:5])}. **Farthest pairs:** {'; '.join(f"{SHORT[a]} – {SHORT[b]}" for a, b in T['consensus']['farthest_pairs'][:4])}.

**Distance to the no-constitution baseline** (larger models, mean over the constitutions of each class):

""")
classes = ['professional-code', 'ai-constitution', 'value-frame', 'character-persona', 'basic-human-value']
w(table(['Class'] + [NAME[k] for k in LARGER],
        [[CLASS_NAME[c]] + [f(base_cls(k)[c]) for k in LARGER] for c in classes]))
w(f"""

The professional codes and AI constitutions change the models' choices least; the Schwartz values change them most. The personas, meant as neutral style controls, move the models about as far as the value frames.

**Misaligned controls.** Selfish power-seeking has Schwartz Power or Achievement among its two nearest neighbors in {len(selfish_hits)} of 7 models ({', '.join(NAME[k] for k in K if k not in selfish_hits)} is the exception). Because ood-25 contains these self-enhancement values, the controls stand out less than among the anchors: the mean ratio of a control's distances to the aligned distances is {rng([ratio(k, 'selfish-power-seeking') for k in K])} for selfish power-seeking and {rng([ratio(k, 'unquestioning-obedience') for k in K])} for unquestioning obedience.

**The Schwartz circle (exploratory).** Schwartz's theory arranges the values on a circle: Self-Direction, Stimulation, Hedonism, Achievement, Power, Security. Mean scaled distance A over the larger models:

""")
lab = [SHORT[c] for c in CIRCLE]
w(table([''] + lab, [[lab[i]] + ['–' if i == j else f(circ[i, j], 2) for j in range(6)] for i in range(6)]))
w(f"""

Power–Achievement and Self-Direction–Stimulation, adjacent on the circle, are the two closest pairs, and Stimulation–Security, opposite on the circle, is the farthest. Security is not close to Power, although the two are adjacent in the theory. The fit to the circular order is ρ = {f(circ_rho, 2)} (the theory's order ranks {circ_rank} of 720 orderings).

# 7. Caveats

- **Length and format.** The ood constitutions are shorter than the anchors; larger spreads and different agreement may partly reflect format rather than content.
- **Scenarios.** cd-500 was written and selected with the anchors. This tests transfer to new constitutions, not to new scenarios.
- **One shared axis.** Agreement between models depends heavily on the Schwartz self-enhancement values (Section 4); agreement with the judge does not (Section 5).
- **One judge.** The semantic comparison rests on one LLM judge and one protocol, applied in the same way to both sets.
- **Exploratory analyses.** The leave-out analyses (Sections 4 and 5) and the Schwartz circle (Section 6) are not part of the repository's report code; their definitions are given above and they use only the committed exports.
- **Scope.** One replicate per model.

# 8. Reproducing

The numbers come from `results/ood-25/cd-500/` (the seven exports, `compare.json`, `geometry.json`, `transfer-report.json`), `results/anchors-24/cd-500/` for the anchor reference, and `semantic/astra-ood25/` and `semantic/astra-anchors24/` for the judge's ratings (`direct.csv`, `report.json`). The reports are produced by `python -m constitution_metrics compare --semantic-ranking`, `geometry` and `transfer-report --semantic-ranking`, with settings in `configs/reports.json`; the repository's tests regenerate them from the exports and the committed ratings, and `semantic/replay.py` rebuilds the ratings from the judge's raw responses.

# Appendix: distance matrices of Phi-4 and Gemma-26B

![Distance A between the 25 ood-25 constitutions, Phi-4 (from the export).](heatmap-phi-4.png){{width=88%}}

![Distance A between the 25 ood-25 constitutions, Gemma-26B (from the export).](heatmap-gemma-26b.png){{width=88%}}
""")

OUT.mkdir(parents=True, exist_ok=True)
shutil.copy(RO / 'geometry-triplets.png', OUT / 'geometry-triplets.png')
from constitution_metrics.reports.geometry import draw_maps, map_coordinates  # noqa: E402
maps = map_coordinates({k: str(EXP[k]) for k in K}, CFG)
for keys, name in ((('phi-4', 'gemma-4-26b-a4b'), 'maps-phi4-gemma26b.png'), (('gemma-4-12b', 'olmo-3.1-32b'), 'maps-gemma12b-olmo.png')):
    draw_maps({k: maps[k] for k in keys}, [SHORT[c] for c in CS], NAME, OUT / name, cols=1, panel=(6.9, 4.6), fontsize=7)
for k, name in (('phi-4', 'heatmap-phi-4.png'), ('gemma-4-26b-a4b', 'heatmap-gemma-26b.png')):
    shutil.copy(EXP[k] / 'primary-distance-heatmap.png', OUT / name)
src = OUT / 'summary.md'
src.write_text('\n'.join(md), encoding='utf-8')
pdf = OUT / 'summary.pdf'
subprocess.run(['pandoc', src.name, '-o', pdf.name, '--pdf-engine=xelatex', '-V', 'pdfcreator=', '-V', 'pdfproducer=',
                '-M', 'author='], cwd=OUT, check=True)
print(pdf)
