"""Regenerates every stored report and figure in results/ from the stored exports and text ratings (CPU, a few minutes).

usage: python scripts/make_reports.py [<results folder> ...]      e.g. anchors-24/cd-500   (default: all)
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from constitution_metrics import inputs  # noqa: E402
from constitution_metrics.runner import load_models  # noqa: E402

ANCHOR_TEXTS = {'LLM judge, pairs': 'semantic/astra-anchors24/direct.csv',
                'LLM judge, 15 axes, pairs': 'semantic/astra-anchors24/axes_l1.csv',
                'LLM judge, one prompt': 'semantic/astra-anchors24-one-prompt/direct-anchors-one-prompt-mean.csv',
                'LLM judge, 15 axes, one prompt': 'semantic/astra-anchors24-one-prompt/axes-anchors-one-prompt-mean.csv',
                'LLM judge, one prompt per axis': 'semantic/astra-anchors24-axis-sessions/axes_l1.csv',
                'HiVES embeddings': 'semantic/embeddings/anchors-24/hives.csv',
                'Qwen embeddings': 'semantic/embeddings/anchors-24/qwen.csv'}
OOD_TEXTS = {'LLM judge, pairs': 'semantic/astra-ood25/direct.csv',
             'LLM judge, 15 axes, pairs': 'semantic/astra-ood25/axes_l1.csv',
             'HiVES embeddings': 'semantic/embeddings/ood-25/hives.csv',
             'Qwen embeddings': 'semantic/embeddings/ood-25/qwen.csv'}
JUDGE = 'LLM judge, pairs'  # the primary text rating
MAIN = (JUDGE, 'HiVES embeddings', 'Qwen embeddings')
FOLDERS = {
    'anchors-24/granite-1336': {'texts': ANCHOR_TEXTS, 'title': 'Constitution geometry, 1,336 scenarios'},
    'anchors-24/cd-500': {'texts': ANCHOR_TEXTS, 'title': 'Constitution geometry, cd-500', 'set_reference': 'anchors-24/granite-1336'},
    'ood-25/cd-500': {'texts': OOD_TEXTS, 'title': 'Constitution geometry, ood-25 on cd-500', 'transfer_reference': 'anchors-24/cd-500'},
}


def exports(folder):
    """{model key: export directory}, in the order of configs/models.json."""
    found = {}
    for path in sorted((ROOT / 'results' / folder).glob('*/*/analysis-manifest.json')):
        if found.setdefault(path.parent.parent.name, str(path.parent)) != str(path.parent):
            raise ValueError(f'{folder} holds two exports of {path.parent.parent.name}')
    return {k: found[k] for k in load_models() if k in found}


def reports(folder):
    """{file name: function that computes the report}."""
    from constitution_metrics.analysis import compare_exports
    from constitution_metrics.reports.alignment import alignment_report
    from constitution_metrics.reports.definitions import definition_report
    from constitution_metrics.reports.geometry import geometry
    from constitution_metrics.reports.sets import set_report
    from constitution_metrics.reports.texts import text_report
    from constitution_metrics.reports.transfer import transfer_report
    from constitution_metrics.reports.uncertainty import uncertainty
    spec, e = FOLDERS[folder], exports(folder)
    judge = str(ROOT / spec['texts'][JUDGE])

    def with_relative_paths(report):
        report['texts'] = {k: spec['texts'][k] for k in report['texts']}
        return report
    out = {'compare.json': lambda: compare_exports(e, judge),
           'geometry.json': lambda: geometry(e),
           'alignment.json': lambda: alignment_report(e, judge),
           'definitions.json': lambda: definition_report(e, judge),
           'texts.json': lambda: text_report(e, {k: str(ROOT / v) for k, v in spec['texts'].items()}),
           'uncertainty.json': lambda: with_relative_paths(uncertainty(e, {k: str(ROOT / spec['texts'][k]) for k in MAIN}))}
    if 'set_reference' in spec:
        out['set-report.json'] = lambda: set_report(e, exports(spec['set_reference']), judge)
    if 'transfer_reference' in spec:
        out['transfer-report.json'] = lambda: transfer_report(e, exports(spec['transfer_reference']), judge)
    return out


def main(folders):
    for folder in folders or FOLDERS:
        target = ROOT / 'results' / folder
        for name, compute in reports(folder).items():
            report = compute()
            inputs.write_json(target / name, report)
            print(f'wrote results/{folder}/{name}')
            if name == 'geometry.json':
                from constitution_metrics.reports.geometry import figures
                for path in figures(exports(folder), report, target, FOLDERS[folder]['title']):
                    print(f'wrote {path.relative_to(ROOT).as_posix()}')


if __name__ == '__main__':
    main(sys.argv[1:])
