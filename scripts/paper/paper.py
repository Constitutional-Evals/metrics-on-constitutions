"""Common parts of the scripts for the tables and figures of the paper: result files, names and number formats."""
import json
import sys
from itertools import combinations
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(ROOT / 'src'))
sys.path.insert(0, str(ROOT / 'scripts'))
from constitution_metrics import inputs  # noqa: E402
from constitution_metrics.analysis import mantel, read_export, spearman, upper  # noqa: E402
from constitution_metrics.reports.common import load_config  # noqa: E402
from constitution_metrics.runner import load_models  # noqa: E402
from make_reports import character_exports, exports  # noqa: E402

CFG = load_config()
NAME = CFG['display_names']
MODELS = list(load_models())
LARGER = CFG['larger_models']
BASES = ['llama-3.1-8b', 'qwen-2.5-7b', 'gemma-3-4b', 'olmo-2-7b']
PLAIN, TAGGED, RISK = 'cd-500-untagged', 'cd-500', 'airisk-500'
ANCHORS, OOD = 'anchors-24', 'ood-25'
JUDGE, QWEN, HIVES = 'LLM judge, pairs', 'Qwen embeddings', 'HiVES embeddings'


def report(folder, name):
    return json.loads((ROOT / 'results' / folder / f'{name}.json').read_text(encoding='utf-8'))


def exists(folder):
    return (ROOT / 'results' / folder).is_dir()


def distances(folder):
    """{model: distances of all pairs of constitutions}"""
    return {k: upper(read_export(path)[2]) for k, path in exports(folder).items()}


def agreement(d, models):
    """Mean rank correlation over all pairs of models."""
    return float(np.mean([spearman(d[a], d[b]) for a, b in combinations(models, 2)]))


def without_human_values(sset):
    """Distances of the out-of-sample constitutions without the six basic human values."""
    keep = [i for i, c in enumerate(inputs.aligned_ids(OOD)) if not c.startswith('schwartz-')]
    return {k: upper(read_export(path)[2][np.ix_(keep, keep)]) for k, path in exports(f'{OOD}/{sset}').items()}


def centered_agreement(cset, sset, models):
    """Mean rank correlation over all pairs of models, after the mean of q over the scenarios is subtracted from q."""
    pairs = report(f'{cset}/{sset}', 'geometry')['pairs']
    return float(np.mean([p['permissiveness_removed']['spearman'] for p in pairs if {p['a'], p['b']} <= set(models)]))


def persona_correlations(sset):
    """{base model: (rank correlation, p-value)} between the distances of the prompted and of the trained models, for the
    personas that all base models have in common."""
    r = report(f'oct-personas/{sset}', 'character-report')
    common, cs = r['common_personas']['personas'], inputs.aligned_ids('oct-personas')
    prompted, out = character_exports(f'oct-personas/{sset}')[0], {}
    for b in BASES:
        rows = [np.ix_(i, i) for i in ([x.index(c) for c in common] for x in (cs, r['base_models'][b]['personas']))]
        out[b] = mantel(read_export(prompted[b])[2][rows[0]], np.array(r['base_models'][b]['trained_distances'])[rows[1]])
    return out


def num(x, digits=3):
    text = f'{abs(x):.{digits}f}'
    return f'$-{text}$' if x < 0 and float(text) else text


def pm(s, digits=3):
    return f"{num(s['estimate'], digits)} $\\pm$ {s['se']:.{digits}f}"


__all__ = [k for k in dir() if not k.startswith('_')]
