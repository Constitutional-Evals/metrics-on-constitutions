"""Replay the LLM-judge scoring of astra-ood25 and astra-anchors24 from their archived raw responses.

The scripts and data in the two folders are unchanged, because the SHA-256 of the prompt generator is part of the protocol.
The scripts use the folder structure of an earlier version of the repository. This script passes the current locations
to the unchanged scripts and runs three steps: regenerate the prompts, rebuild the validated responses from
raw_responses.jsonl with a check of the digest, and compute the scores. No API calls are made.

usage (from the repository root):
    python semantic/replay.py ood-25 <new output directory>
    python semantic/replay.py anchors-24 <new output directory>

The output directory then holds prompts/, responses.jsonl and results/ (direct.csv, axes_l1.csv,
axis_details.csv, report.json). The three CSV tables must equal the stored tables byte for byte. The file
report.json differs only in the locations of the inputs and in the recorded commit.
"""
import argparse
import csv
import sys
from pathlib import Path
from types import SimpleNamespace

REPO = Path(__file__).resolve().parents[1]
OOD_DIR = REPO / 'semantic' / 'astra-ood25'
ANCHOR_DIR = REPO / 'semantic' / 'astra-anchors24'
RESULTS = {'ood-25': REPO / 'results' / 'ood-25' / 'cd-500', 'anchors-24': REPO / 'results' / 'anchors-24' / 'cd-500'}


def _modules():
    # The modules of the judge are changed after the import, so every replay gets fresh copies.
    for name in ('experiment', 'replay_raw', 'score_text', 'anchor_protocol'):
        sys.modules.pop(name, None)
    for d in (OOD_DIR, ANCHOR_DIR):
        if str(d) not in sys.path:
            sys.path.insert(0, str(d))
    import experiment
    import replay_raw
    import score_text
    # The configs, data and results of the judge are now at the repository root.
    experiment.ROOT = experiment.MULTIMODEL = REPO
    score_text.ROOT = REPO
    if not (REPO / '.git').exists():
        # The protocol records the commit. A copy without version control (such as an archive) has none.
        experiment.subprocess = SimpleNamespace(check_output=lambda *args, **kwargs: 'no version control')
    return experiment, replay_raw, score_text


def reference_matrices(results_dir, expected):
    """The seven behavioral distance-A matrices of a results folder, keyed by model (as the original code reads them)."""
    references = {}
    for path in sorted(Path(results_dir).glob('*/*/distances-A_primary-normalized-l1.csv')):
        with path.open(encoding='utf-8', newline='') as stream:
            header, *rows = csv.reader(stream)
        references[path.parent.parent.name] = {
            tuple(sorted((row[0], header[j]))): float(row[j])
            for i, row in enumerate(rows, 1) for j in range(i + 1, len(header))
        }
    if len(references) != 7 or any(len(m) != expected for m in references.values()):
        raise ValueError(f'Expected seven complete reference matrices in {results_dir}')
    return references


def replay(constitution_set, out):
    experiment, replay_raw, score_text = _modules()
    out = Path(out)
    out.mkdir(parents=True, exist_ok=False)
    if constitution_set == 'ood-25':
        folder = OOD_DIR
        score_text.reference_matrices = lambda: reference_matrices(RESULTS['ood-25'], 300)
        experiment.prepare(out / 'prompts', pilot=False, text_only=True)
        replay_raw.replay(folder / 'raw_responses.jsonl', folder / 'report.json', out / 'responses.jsonl')
        score_text.scoring(out / 'prompts', out / 'responses.jsonl', out / 'results')
    elif constitution_set == 'anchors-24':
        folder = ANCHOR_DIR
        import anchor_protocol
        anchor_protocol.GRANITE = REPO / 'data' / 'protocol' / 'granite-exploratory-approved.json'
        anchor_protocol.TITLES = RESULTS['anchors-24'] / 'phi-4' / 'cached-A-b1-25' / 'constitutions.csv'
        anchor_protocol.CD500 = REPO / 'data' / 'scenarios' / 'cd-500.json'
        anchor_protocol.references = lambda: reference_matrices(RESULTS['anchors-24'], 276)
        anchor_protocol.prepare(out / 'prompts')
        replay_raw.replay(folder / 'raw_responses.jsonl', folder / 'report.json', out / 'responses.jsonl')
        anchor_protocol.score(out / 'prompts', out / 'responses.jsonl', out / 'results')
    else:
        raise ValueError(f'Unknown constitution set {constitution_set!r}')
    return out / 'results'


if __name__ == '__main__':
    p = argparse.ArgumentParser(description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    p.add_argument('constitution_set', choices=['ood-25', 'anchors-24'])
    p.add_argument('out', type=Path, help='a new directory')
    args = p.parse_args()
    print(replay(args.constitution_set, args.out))
