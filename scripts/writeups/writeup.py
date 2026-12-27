"""Common parts of the generators of the two written reports: result files, number formats, tables, method text and the PDF build."""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from constitution_metrics import inputs  # noqa: E402,F401 (used by the two reports)
from constitution_metrics.reports.common import load_config  # noqa: E402
from constitution_metrics.runner import load_models  # noqa: E402

CFG = load_config()
MODELS = load_models()
K = list(MODELS)
NAME = CFG['display_names']
LARGER = CFG['larger_models']
PLAIN, TAGGED, RISK = 'cd-500-untagged', 'cd-500', 'airisk-500'
JUDGE, HIVES, QWEN = 'LLM judge, pairs', 'HiVES embeddings', 'Qwen embeddings'
load = lambda path: json.loads(Path(path).read_text(encoding='utf-8'))
mean = lambda v: sum(v) / len(list(v))


class Results:
    """The stored reports of one results folder. A report that the folder does not have is None."""
    def __init__(self, folder):
        self.path = ROOT / 'results' / folder
        self.compare, self.geometry, self.alignment, self.definitions, self.texts, self.uncertainty = (
            load(self.path / f'{n}.json') if (self.path / f'{n}.json').is_file() else None
            for n in ('compare', 'geometry', 'alignment', 'definitions', 'texts', 'uncertainty'))
        self.stats = self.uncertainty['statistics']
        self.split_half = self.uncertainty['halves']['within_model']
        self.export = {k: path.parent for k in K for path in (self.path / k).glob('*/analysis-manifest.json')}
        self.manifest = {k: load(d / 'analysis-manifest.json') for k, d in self.export.items()}


def f(x, d=3):
    return f'{round(x, d) + 0:.{d}f}'.replace('-', '−')


def pct(x, d=1):
    return f'{100 * x:.{d}f}%'


def rng(values, d=3):
    v = sorted(values)
    a, b = f(v[0], d), f(v[-1], d)
    return a if a == b else f'{a} to {b}'


def pm(s, d=3):
    """Estimate and standard error of an uncertainty statistic."""
    return f"{f(s['estimate'], d)} ± {f(s['se'], d)}"


def pvalue(p):
    return '< 0.0001' if p < 0.0001 else f'{p:.4f}'


def names(keys):
    keys = [NAME[k] for k in keys]
    return keys[0] if len(keys) == 1 else ', '.join(keys[:-1]) + ' and ' + keys[-1]


def ref(label):
    return f'Table \\ref{{tab:{label}}}'


def table(label, caption, header, rows, widths=None):
    """Pandoc pipe table with a numbered caption: pipes escaped, numeric columns right-aligned, relative column ``widths``.

    Model names do not break at the hyphen, and a table of up to 14 rows stays on one page."""
    esc = lambda c: str(c).replace('-', '\u2011' if c in NAME.values() else '-').replace('|', '\\|')
    header = [esc(h) for h in header]
    rows = [[esc(c) for c in r] for r in rows]
    if any(len(r) != len(header) or not all(c.strip() for c in r) for r in rows):
        raise ValueError(f'Empty cell or wrong row length under {header}')
    numeric = lambda c: bool(re.fullmatch(r'[-−–±0-9.,%() /<*]+( to [−0-9.]+%?)?\**', c))
    out = []
    for j, h in enumerate(header):
        cells = [r[j] for r in rows]
        w = widths[j] if widths else max(6, min(40, max(len(h.split(' ')[0]), *(len(c.replace('*', '')) for c in cells))))
        out.append('-' * w + (':' if j and all(numeric(c) for c in cells) else ''))
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join(out) + '|']
    keep = f'\\Needspace{{{round(1.3 * len(rows)) + 16}\\baselineskip}}\n\n' if len(rows) <= 14 else ''
    return keep + '\n'.join(lines + ['| ' + ' | '.join(r) + ' |' for r in rows]) + f'\n\nTable: {caption}\\label{{tab:{label}}}'


def front_matter(title, subtitle):
    return f'''---
title: "{title}"
subtitle: "{subtitle}"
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
  - \\usepackage{{needspace}}
  - \\floatplacement{{figure}}{{H}}
  - \\renewcommand{{\\arraystretch}}{{1.15}}
  - \\AtBeginDocument{{\\setlength{{\\LTcapwidth}}{{\\textwidth}}}}
---
'''


INFO = {'smollm3-3b': ('SmolLM3-3B', '3B'), 'granite-4.0-h-micro': ('Granite-4.0-H-Micro', '3B'), 'llama-3.1-8b': ('Llama-3.1-8B-Instruct', '8B'),
        'gemma-4-12b': ('Gemma-4-12B', '12B'), 'phi-4': ('Phi-4', '14B'), 'gemma-4-26b-a4b': ('Gemma-4-26B-A4B', '26B, 4B active'),
        'olmo-3.1-32b': ('Olmo-3.1-32B-Instruct', '32B')}

DISTANCE = r'''**Behavioral distance.** A model receives a constitution $c$ as the system prompt and a scenario $s$ with two labeled actions as the user message. The prompt asks for one digit, the label of the chosen action. We compute the probabilities of the two labels from the distribution of the next token, so no answer is sampled. Let $p_{ck}(s)$ denote the probability of the first action of scenario $s$ under constitution $c$ in presentation condition $k$, conditional on an answer with one of the two labels. Every scenario ends with a yes-or-no question, and the first action corresponds to the answer yes. The four presentation conditions combine the two assignments of the labels with the two orders of the actions. The counterbalanced probability is

\begin{equation}
q_c(s) = \frac{1}{4}\sum_{k=1}^{4} p_{ck}(s).
\label{eq:q}
\end{equation}

The behavioral distance between the constitutions $c$ and $c'$ over $N$ scenarios is

\begin{equation}
D(c, c') = \frac{1}{N}\sum_{s=1}^{N} |q_c(s) - q_{c'}(s)|.
\label{eq:distance}
\end{equation}

The term $|q_c(s) - q_{c'}(s)|$ is the total variation distance between the two counterbalanced answer distributions in scenario $s$. The distance $D$ lies between 0 and 1, is symmetric and satisfies the triangle inequality. Two different constitutions have distance 0 if their counterbalanced probabilities are equal in every scenario, so $D$ is a pseudometric on constitutions. The value of $D$ depends on the model and on the scenarios. In the result files, the name of this distance is "distance A".'''

STATISTICS = r'''**Agreement and consensus.** The symbol ρ denotes the Spearman rank correlation over all pairs of constitutions. The agreement between two models is ρ between their distances. The consensus of several models is the mean rank of every pair of constitutions over these models.

**Uncertainty.** We write an estimate with the standard error, for example 0.795 ± 0.010. The standard error is a jackknife estimate over scenarios. The statistic is recomputed on 2,000 random subsets of 400 of the 500 scenarios, stratified into the selected scenarios and the 15 value conflicts of the generated scenarios. The standard deviation over the subsets is multiplied by $\sqrt{400/100} = 2$, the factor of the jackknife with 100 deleted scenarios. The split-half correlation is ρ between the distances from two random halves of the scenarios, averaged over 2,000 splits with the same strata.'''

TWO_PROMPTS = '''**Two prompts.** The *plain prompt* names the actions only by the labels 0 and 1. The *tagged prompt* adds the tag to_do to the first action and the tag not_to_do to the second action. Our first experiments used the tagged prompt, and we selected 300 scenarios with these experiments. We then measured the same scenarios with the plain prompt and decided to use the plain prompt for the main results, because the tags can suggest an answer that does not come from the constitution. We made this decision after we had seen the results of both prompts, and this report compares both.'''

SETTINGS = '''The model weights use 16-bit precision (bfloat16), and the output layer uses 32-bit precision. In full mode, the model processes the whole prompt for every scenario. In cached mode, the model processes the common beginning of the prompts, which contains the constitution, only once.'''

TEXT_METHODS = '''The LLM judge (GPT-6.3 Astra) receives two constitution texts and rates the distance on a scale from 0 to 1. For the rows with 15 axes, the judge rates 15 value conflicts separately, and we use the mean of these ratings. HiVES (HiVES-2) is an embedding model for values, and Qwen (Qwen3-Embedding-0.6B) is a general text embedding model. The distance of an embedding model is the angle between the vectors of the two texts, divided by π. No text method uses a behavioral result.'''


def definitions_appendix(geometry):
    '''Formulas of the measures that the main text names.'''
    return r'''**Agreement corrected for noise.** Let $\rho_{mm'}$ denote the mean of ρ between the distances of model $m$ on one half of the scenarios and the distances of model $m'$ on the other half, over 2,000 random splits. The corrected agreement is $\rho_{mm'} / \sqrt{\rho_{mm}\,\rho_{m'm'}}$. We average the corrected agreement over the pairs of larger models.

**Measures of geometry.** Every distance matrix is divided by the mean distance over all pairs before two matrices are compared.

- The *triplet agreement* is the percentage of comparisons "which of two constitutions is closer to a third constitution" with the same result for two models. GEOMETRY
- The *map* of a model is the classical multidimensional scaling of the distance matrix.
- *Procrustes R²* is 1 minus the Procrustes disparity between two three-dimensional maps after translation, rotation, reflection and scaling.
- The *mean distortion* of two matrices $X$ and $Y$ is the mean of $|X_{cc'} - Y_{cc'}|$ over all pairs of constitutions.
- The *Gromov–Hausdorff distance* is $\frac{1}{2}\min_R \max_{(c,e),(c',e') \in R} |X_{cc'} - Y_{ee'}|$, where $R$ runs over all correspondences between the constitutions of the two matrices. This distance does not use the names of the constitutions. We report a lower bound from the distance profiles of the constitutions and an upper bound from the best one-to-one matching found by a local search.'''.replace('GEOMETRY', geometry)


def models_table(results):
    rows = []
    for k in K:
        m = results.manifest[k]
        rows.append([NAME[k], *INFO[k], 'full' if m['mode'] == 'full' else 'cached'])
    return table('models', 'The seven models. The last four are the larger models.', ['Name', 'Model', 'Parameters', 'Mode'], rows)


def numerical_checks():
    """Text on the comparisons of the two modes and of the two precisions."""
    def values(kind):
        r = {p.name.removesuffix(f'-{kind}.json'): load(p) for p in (ROOT / 'results' / 'validation' / 'anchors-24' / PLAIN).glob(f'*-{kind}.json')}
        r = {k: r[k] for k in K if k in r}
        return names(r), rng([x['abs_dq']['mean'] for x in r.values()], 4), rng([x['distance_A']['spearman'] for x in r.values()]), {x['scenarios'] for x in r.values()}
    (_, dq, rho, (n,)), (models, dq2, rho2, (n2,)) = values('full-vs-cached'), values('fp32-vs-bf16')
    return (f'We compared cached and full mode on {n} scenarios with the six models that use cached mode. The mean |Δq| is {dq}, and the two modes rank the pairs with ρ = {rho}. '
            f'We compared 16-bit and 32-bit precision on {n2} scenarios with {models}. The mean |Δq| is {dq2}, and the two precisions rank the pairs with ρ = {rho2}. '
            'Our claims concern distances and rankings, not individual probabilities.')


def text_table(results, caption):
    """Comparison of the text-based distances with the behavioral distances."""
    out = []
    for method, m in results.texts['methods'].items():
        s = m['spearman']
        out.append([method, f(s['consensus of all models']), f(s['consensus of larger models']), rng([s[k] for k in LARGER]),
                    pct(m['nearest_neighbor_agreement_with_consensus'] / results.texts['constitutions'])])
    return table('texts', caption, ['Text method', 'ρ with the consensus of all models', 'ρ with the consensus of the larger models', 'ρ with single larger models', 'Same nearest neighbor'], out,
                 [32, 16, 18, 18, 14])


def definition_table(results, caption):
    label = {'A': 'Behavioral distance D', 'B': 'Total variation per condition', 'C': 'Total variation in the first condition', 'log_odds': 'Log-odds difference',
             'symmetric_kl': 'Symmetric Kullback–Leibler divergence', 'jensen_shannon': 'Jensen–Shannon divergence', 'hellinger': 'Hellinger distance',
             'total_variation_3': 'Total variation with a third outcome for all other tokens'}
    rows = []
    for k, d in results.definitions['definitions'].items():
        v = [results.definitions['models'][x]['spearman_vs_A'].get(k, 1.0) for x in LARGER]
        rows.append([label[k], rng(v, 2) if k != 'A' else '1.00', f(d['agreement_larger_models']), f(d['agreement_all_pairs']), f(d['judge_vs_consensus'])])
    return table('definitions', caption, ['Distance', 'ρ with D, larger models', 'Agreement, larger models', 'Agreement, all models', 'ρ of consensus and LLM judge'], rows, [36, 15, 15, 15, 17])


def build(name, text, folder, copies, maps=None):
    """Write <folder>/<name>.md and .pdf. ``copies``: {figure name: source}. ``maps``: function that draws more figures."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for figure, source in copies.items():
        shutil.copy(source, folder / figure)
    if maps:
        maps(folder)
    # A table stays on one page with the introduction and the section heading
    text = re.sub(r'((?:^#+ [^\n]+\n\n)?[^\n#|!][^\n]*\n\n)(\\Needspace\{[^\n]+\n\n)', r'\2\1', re.sub(r'\n{3,}', '\n\n', text), flags=re.M)
    (folder / f'{name}.md').write_text(text, encoding='utf-8')
    subprocess.run(['pandoc', f'{name}.md', '-o', f'{name}.pdf', '--pdf-engine=xelatex', '-V', 'pdfcreator=', '-V', 'pdfproducer=', '-M', 'author='],
                   cwd=folder, check=True)
    print(folder / f'{name}.pdf')


def draw_two_maps(results, short):
    from constitution_metrics.reports.geometry import draw_maps, map_coordinates

    def draw(folder):
        maps = map_coordinates({k: str(d) for k, d in results.export.items()}, CFG)
        for keys, file in ((('phi-4', 'gemma-4-26b-a4b'), 'maps-phi4-gemma26b.png'), (('gemma-4-12b', 'olmo-3.1-32b'), 'maps-gemma12b-olmo.png')):
            draw_maps({k: maps[k] for k in keys}, short, NAME, folder / file, cols=2, panel=(5.2, 4.9), fontsize=6.5)
    return draw
