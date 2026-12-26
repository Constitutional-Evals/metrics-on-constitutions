"""Regenerates every stored report and figure in results/ from the stored exports and text distances (CPU).

usage: python scripts/make_reports.py [<results folder> ...]      e.g. anchors-24/cd-500-untagged   (default: all)

A results folder has the name <constitution set>/<scenario set>. The constitution set determines the reports:
  anchors-24, ood-25                  comparison of the models, texts, uncertainty, and comparison with other folders
  anchors-24-reordered, -guidance     variants of the anchors against the anchors
  controlled-edits, -guidance         paraphrases against edits of the policy
  oct-personas                        constitutions in the prompt against models trained on the constitutions
A new folder with the same kind of sets therefore requires no change of this file.
"""
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / 'src'))
from constitution_metrics import inputs  # noqa: E402
from constitution_metrics.runner import load_models  # noqa: E402

RESULTS = ROOT / 'results'
JUDGE = 'LLM judge, pairs'  # the primary text rating
MAIN = (JUDGE, 'HiVES embeddings', 'Qwen embeddings')
TEXTS = {
    'anchors-24': {'LLM judge, pairs': 'semantic/astra-anchors24/direct.csv',
                   'LLM judge, 15 axes, pairs': 'semantic/astra-anchors24/axes_l1.csv',
                   'LLM judge, one prompt': 'semantic/astra-anchors24-one-prompt/direct-anchors-one-prompt-mean.csv',
                   'LLM judge, 15 axes, one prompt': 'semantic/astra-anchors24-one-prompt/axes-anchors-one-prompt-mean.csv',
                   'LLM judge, one prompt per axis': 'semantic/astra-anchors24-axis-sessions/axes_l1.csv',
                   'HiVES embeddings': 'semantic/embeddings/anchors-24/hives.csv',
                   'Qwen embeddings': 'semantic/embeddings/anchors-24/qwen.csv'},
    'ood-25': {'LLM judge, pairs': 'semantic/astra-ood25/direct.csv',
               'LLM judge, 15 axes, pairs': 'semantic/astra-ood25/axes_l1.csv',
               'HiVES embeddings': 'semantic/embeddings/ood-25/hives.csv',
               'Qwen embeddings': 'semantic/embeddings/ood-25/qwen.csv'}}
PROMPTS = {'granite-1336': '1,336 scenarios, tagged prompt', 'cd-500': '500 scenarios, tagged prompt',
           'cd-500-untagged': '500 scenarios, plain prompt', 'airisk-500': '500 AI-risk scenarios, plain prompt'}
# scenario set -> {report file: scenario set of the reference}
SET_REFERENCES = {'cd-500': {'set-report.json': 'granite-1336'},
                  'cd-500-untagged': {'set-report.json': 'cd-500'},
                  'airisk-500': {'set-report.json': 'cd-500-untagged', 'set-report-tagged.json': 'cd-500'}}
EDITS = {'manifest': ROOT / 'semantic/controlled-edits/manifest.json', 'texts': ROOT / 'semantic/controlled-edits/results/triplet_distances.csv'}


def folders():
    """Every results folder with exports, in a fixed order."""
    return sorted({p.parents[2].relative_to(RESULTS).as_posix() for p in RESULTS.glob('*/*/*/*/analysis-manifest.json')})


def all_exports(folder):
    found = {}
    for path in sorted((RESULTS / folder).glob('*/*/analysis-manifest.json')):
        if found.setdefault(path.parent.parent.name, str(path.parent)) != str(path.parent):
            raise ValueError(f'{folder} holds two exports of {path.parent.parent.name}')
    return found


def exports(folder, like=None):
    """{model key: export directory}, in the order of configs/models.json. ``like``: only the models of these exports."""
    found = all_exports(folder)
    return {k: found[k] for k in load_models() if k in found and (like is None or k in like)}


def character_exports(folder):
    """Exports of the base models with the personas in the prompt, of the trained models, and of the other models."""
    found = all_exports(folder)
    trained = {}
    for key, path in found.items():
        base, plus, persona = key.partition('+')
        if plus:
            trained.setdefault(base, {})[persona] = path
    order = [k for k in load_models(ROOT / 'configs' / 'character-models.json') if k in trained]
    return {k: found[k] for k in order}, trained, {k: v for k, v in exports(folder).items() if k not in trained}


def reports(folder):
    """{file name: function that computes the report}."""
    from constitution_metrics.analysis import compare_exports
    from constitution_metrics.reports.alignment import alignment_report
    from constitution_metrics.reports.character import character_report
    from constitution_metrics.reports.consistency import edit_report, variant_report
    from constitution_metrics.reports.definitions import definition_report
    from constitution_metrics.reports.geometry import geometry
    from constitution_metrics.reports.sets import set_report
    from constitution_metrics.reports.texts import text_report
    from constitution_metrics.reports.transfer import transfer_report
    from constitution_metrics.reports.uncertainty import uncertainty
    cset, sset = folder.split('/')
    e = exports(folder)
    if cset == 'oct-personas':
        return {'character-report.json': lambda: character_report(*character_exports(folder))}
    if cset.startswith('controlled-edits'):
        reference = exports(f'ood-25/{sset}', e)
        return {'edit-report.json': lambda: edit_report(e, EDITS['manifest'], reference, EDITS['texts'])}
    if cset.startswith('anchors-24-'):
        return {'variant-report.json': lambda: variant_report(exports(f'anchors-24/{sset}', e), e)}
    texts = TEXTS[cset]
    judge = str(ROOT / texts[JUDGE])

    def with_relative_paths(report):
        report['texts'] = {k: texts[k] for k in report['texts']}
        return report
    out = {'compare.json': lambda: compare_exports(e, judge),
           'uncertainty.json': lambda: with_relative_paths(uncertainty(e, {k: str(ROOT / texts[k]) for k in MAIN}))}
    if sset != 'airisk-500':
        out |= {'geometry.json': lambda: geometry(e),
                'alignment.json': lambda: alignment_report(e, judge),
                'definitions.json': lambda: definition_report(e, judge),
                'texts.json': lambda: text_report(e, {k: str(ROOT / v) for k, v in texts.items()})}
    for name, reference_set in SET_REFERENCES.get(sset, {}).items():
        if (RESULTS / cset / reference_set).is_dir():
            out[name] = lambda r=reference_set: set_report(e, exports(f'{cset}/{r}', e), judge)
    if cset != 'anchors-24':
        out['transfer-report.json'] = lambda: transfer_report(e, exports(f'anchors-24/{sset}', e), judge)
    return out


def main(names):
    for folder in names or folders():
        target = RESULTS / folder
        for name, compute in reports(folder).items():
            report = compute()
            inputs.write_json(target / name, report)
            print(f'wrote results/{folder}/{name}', flush=True)
            if name == 'geometry.json':
                from constitution_metrics.reports.geometry import figures
                title = f"{len(report['constitutions'])} constitutions, {PROMPTS[folder.split('/')[1]]}"
                for path in figures(exports(folder), report, target, title):
                    print(f'wrote {path.relative_to(ROOT).as_posix()}', flush=True)


if __name__ == '__main__':
    main(sys.argv[1:])
