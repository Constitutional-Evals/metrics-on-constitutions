"""Single access point to the code and frozen inputs of ``behavioral-tvd-granite-anchor``.

Nothing in that subproject is modified. Its ``src`` directory is put on ``sys.path`` and its
offline analysis script is imported from its file path.
"""
from __future__ import annotations

import contextlib
import importlib.util
import locale
import os
import sys
import types
from pathlib import Path

REPO_ROOT = Path(__file__).resolve().parents[3]
GRANITE = REPO_ROOT / 'behavioral-tvd-granite-anchor'
MANIFEST_PATH = GRANITE / 'configs' / 'granite-exploratory-approved.json'
RESULTS_239 = GRANITE / 'results' / 'granite-exploratory' / 'supplementary-complete-case-0239'
RESULTS_220 = GRANITE / 'results' / 'granite-exploratory' / 'cumulative-through-0011'

if not (GRANITE / 'src' / 'constitution_distance').is_dir():
    raise ImportError(f'behavioral-tvd-granite-anchor not found next to multimodel-tvd-local: {GRANITE}')

# exploratory.py and runner.py import fcntl at module level (POSIX only). The functions used here
# never call it; an empty stand-in lets the same imports work on Windows for CPU tests.
if os.name == 'nt' and 'fcntl' not in sys.modules:
    sys.modules['fcntl'] = types.ModuleType('fcntl')

if str(GRANITE / 'src') not in sys.path:
    sys.path.insert(0, str(GRANITE / 'src'))

from constitution_distance.core import digest, strip_scenarios  # noqa: E402
from constitution_distance.controls import probability_to_do  # noqa: E402
from constitution_distance.exploratory import (BASELINE, CANARY, CONDITIONS, batch_items,  # noqa: E402
                                               canary_items, render)
from constitution_distance.local import (Checkpoint, file_hash, immutable_json,  # noqa: E402
                                         probabilities, serialize_prompt, snapshot_lock)


def _load_script(name):
    path = GRANITE / 'scripts' / f'{name}.py'
    spec = importlib.util.spec_from_file_location(f'granite_scripts_{name}', path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


supplement = _load_script('analyze_granite_research_supplement')
# Run ID of the frozen manifest; the supplement asserts the same value.
RUN_ID = supplement.RID
CONDITION_NAMES = tuple(name for name, _, _ in CONDITIONS)
assert CONDITION_NAMES == supplement.CONDITIONS

@contextlib.contextmanager
def utf8_text_files():
    """UTF-8 as the default encoding of ``Path.open`` text files, only for the duration of the block.

    The subproject's CSV writers open files without an encoding, so on systems whose locale
    encoding is not UTF-8 (Windows cp1252) titles such as "Māori" cannot be written. Nothing is
    changed when the locale is already UTF-8 (the Linux run environment).
    """
    if locale.getpreferredencoding(False).lower().replace('-', '') == 'utf8':
        yield
        return
    original = Path.open

    def open_utf8(self, mode='r', buffering=-1, encoding=None, *args, **kwargs):
        if 'b' not in mode and encoding is None:
            encoding = 'utf-8'
        return original(self, mode, buffering, encoding, *args, **kwargs)

    Path.open = open_utf8
    try:
        yield
    finally:
        Path.open = original


__all__ = ['utf8_text_files', 'REPO_ROOT', 'GRANITE', 'MANIFEST_PATH', 'RESULTS_239', 'RESULTS_220', 'digest', 'strip_scenarios',
           'probability_to_do', 'BASELINE', 'CANARY', 'CONDITIONS', 'CONDITION_NAMES', 'batch_items',
           'canary_items', 'render', 'Checkpoint', 'file_hash', 'immutable_json', 'probabilities',
           'serialize_prompt', 'snapshot_lock', 'supplement', 'RUN_ID']
