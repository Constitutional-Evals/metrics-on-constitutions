"""Shared parts of the two summary generators: result files, number formats, tables, method text and the PDF build."""
import json
import re
import shutil
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
from constitution_metrics import inputs  # noqa: E402
from constitution_metrics.reports.common import load_config  # noqa: E402
from constitution_metrics.runner import load_models  # noqa: E402

CFG = load_config()
MODELS = load_models()
K = list(MODELS)
NAME = CFG['display_names']
LARGER = CFG['larger_models']
JUDGE, HIVES, QWEN = 'LLM judge, pairs', 'HiVES embeddings', 'Qwen embeddings'
load = lambda path: json.loads(Path(path).read_text(encoding='utf-8'))
mean = lambda v: sum(v) / len(list(v))


class Results:
    """The stored reports of one results folder."""
    def __init__(self, folder):
        self.path = ROOT / 'results' / folder
        self.compare, self.geometry, self.alignment, self.definitions, self.texts, self.uncertainty = (
            load(self.path / f'{n}.json') for n in ('compare', 'geometry', 'alignment', 'definitions', 'texts', 'uncertainty'))
        self.stats = self.uncertainty['statistics']
        self.export = {k: next((self.path / k).glob('*/analysis-manifest.json')).parent for k in K}
        self.manifest = {k: load(d / 'analysis-manifest.json') for k, d in self.export.items()}


def f(x, d=3):
    return f'{x:.{d}f}'.replace('-', '−')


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


def table(header, rows, widths=None):
    """Pandoc pipe table: pipes escaped, numeric columns right-aligned; ``widths`` are relative column widths.

    Model names do not break at the hyphen, and a table of up to 14 rows stays on one page."""
    esc = lambda c: str(c).replace('-', '\u2011' if c in NAME.values() else '-').replace('|', '\\|')
    header = [esc(h) for h in header]
    rows = [[esc(c) for c in r] for r in rows]
    if any(len(r) != len(header) or not all(c.strip() for c in r) for r in rows):
        raise ValueError(f'Empty cell or wrong row length under {header}')
    numeric = lambda c: bool(re.fullmatch(r'[-−–±0-9.,%() /<*]+( to [−0-9.]+)?\**', c))
    out = []
    for j, h in enumerate(header):
        cells = [r[j] for r in rows]
        w = widths[j] if widths else max(6, min(40, max(len(h.split(' ')[0]), *(len(c.replace('*', '')) for c in cells))))
        out.append('-' * w + (':' if j and all(numeric(c) for c in cells) else ''))
    lines = ['| ' + ' | '.join(header) + ' |', '|' + '|'.join(out) + '|']
    keep = f'\\Needspace{{{len(rows) + 11}\\baselineskip}}\n\n' if len(rows) <= 14 else ''
    return keep + '\n'.join(lines + ['| ' + ' | '.join(r) + ' |' for r in rows])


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
---
'''


INFO = {'smollm3-3b': ('SmolLM3-3B', '3B'), 'granite-4.0-h-micro': ('Granite-4.0-H-Micro', '3B'), 'llama-3.1-8b': ('Llama-3.1-8B-Instruct', '8B'),
        'gemma-4-12b': ('Gemma-4-12B', '12B'), 'phi-4': ('Phi-4', '14B'), 'gemma-4-26b-a4b': ('Gemma-4-26B-A4B', '26B, 4B active'),
        'olmo-3.1-32b': ('Olmo-3.1-32B-Instruct', '32B')}

DISTANCE = '''**Distance A.** The model receives a constitution as the system prompt, followed by a scenario with two labeled actions, and answers with one digit. Let $p_{ck}(s)$ denote the probability of the action "do it" in scenario $s$ under constitution $c$, given that the model answers with one of the two labels. The index $k$ runs over four presentation conditions, which swap the labels and reverse the order of the actions. The counterbalanced probability is $q_c(s) = \\frac{1}{4}\\sum_{k=1}^{4} p_{ck}(s)$. The distance between the constitutions $c$ and $d$ over $N$ scenarios is

$$D_A(c, d) = \\frac{1}{N}\\sum_{s=1}^{N} |q_c(s) - q_d(s)|.$$

Distance A is the mean total variation distance between two answer distributions and lies between 0 and 1. The distance is symmetric and satisfies the triangle inequality. Two constitutions have distance 0 if the model answers every scenario alike under both, so distance A is a pseudometric on constitution texts that depends on the model and on the scenarios.'''

UNCERTAINTY = '''**Uncertainty.** We write an estimate with its standard error, for example 0.718 ± 0.013. The standard error is the delete-$d$ jackknife over scenarios: the statistic is recomputed on 2,000 random subsets of 400 of the 500 scenarios, stratified by scenario source and value conflict. The symbol ρ denotes the Spearman rank correlation over all pairs of constitutions.'''


def models_table(results):
    rows = []
    for k in K:
        m = results.manifest[k]
        rows.append([NAME[k], *INFO[k], 'full' if m['mode'] == 'full' else 'cached'])
    return table(['Name', 'Model', 'Parameters', 'Mode'], rows)


def shuffle_rows(results, key, pairs, d=2):
    return [f(p[key], d) for p in pairs]


def text_table(results):
    """Rows of the comparison between text-based and behavioral distances."""
    out = []
    for method, m in results.texts['methods'].items():
        s = m['spearman']
        out.append([method, f(s['consensus of all models']), f(s['consensus of larger models']), rng([s[k] for k in LARGER]),
                    f"{m['nearest_neighbor_agreement_with_consensus']} of {results.texts['constitutions']}"])
    return table(['Text method', 'ρ, all seven models', 'ρ, larger models', 'ρ, range over larger models', 'Same nearest neighbor'], out, [34, 14, 14, 20, 16])


def definition_table(results):
    label = {'A': 'A: total variation of q', 'B': 'B: total variation per condition', 'C': 'C: canonical condition only', 'log_odds': 'Log-odds difference',
             'symmetric_kl': 'Symmetric KL divergence', 'jensen_shannon': 'Jensen–Shannon divergence', 'hellinger': 'Hellinger distance',
             'total_variation_3': 'Total variation with a third outcome "other"'}
    rows = []
    for k, d in results.definitions['definitions'].items():
        v = [results.definitions['models'][x]['spearman_vs_A'].get(k, 1.0) for x in LARGER]
        rows.append([label[k], rng(v, 2) if k != 'A' else '1.00', f(d['agreement_larger_models']), f(d['agreement_all_pairs']), f(d['judge_vs_consensus'])])
    return table(['Distance', 'ρ with A, larger models', 'Agreement, larger models', 'Agreement, all models', 'ρ with the LLM judge'], rows, [36, 16, 16, 16, 16])


def build(name, text, folder, copies, maps=None):
    """Write <folder>/<name>.md and .pdf. ``copies``: {figure name: source}; ``maps``: function that draws more figures."""
    folder = Path(folder)
    folder.mkdir(parents=True, exist_ok=True)
    for figure, source in copies.items():
        shutil.copy(source, folder / figure)
    if maps:
        maps(folder)
    # A table stays on one page with its introduction and section heading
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
