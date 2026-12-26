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
from constitution_metrics.analysis import read_export, spearman, upper  # noqa: E402
from constitution_metrics.reports.common import load_config  # noqa: E402
from constitution_metrics.runner import load_models  # noqa: E402
from make_reports import exports  # noqa: E402

CFG = load_config()
NAME = CFG['display_names']
MODELS = list(load_models())
LARGER = CFG['larger_models']
BASES = ['llama-3.1-8b', 'qwen-2.5-7b', 'gemma-3-4b', 'olmo-2-7b']
PLAIN, TAGGED, RISK = 'cd-500-untagged', 'cd-500', 'airisk-500'
ANCHORS, OOD = 'anchors-24', 'ood-25'
SETTINGS = [(cset, sset) for cset in (ANCHORS, OOD) for sset in (PLAIN, RISK, TAGGED)]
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


def num(x, digits=3):
    return f'{x:.{digits}f}' if round(x, digits) >= 0 else f'$-{-x:.{digits}f}$'


def pm(s, digits=3):
    return f"{num(s['estimate'], digits)} $\\pm$ {s['se']:.{digits}f}"


__all__ = [k for k in dir() if not k.startswith('_')]
