"""Report commands of python -m constitution_metrics:

  geometry            constitution geometry of a set of exports (JSON, optionally the two figures)
  alignment-report    distortion and Gromov-Hausdorff bounds between the geometries
  uncertainty-report  standard errors, noise against model differences, leave-one-constitution-out ranges
  definition-report   other definitions of the distance, and presentation effects
  text-report         text-based distances (LLM judge, embeddings) against the behavioral distances
  set-report          the exports of one scenario set compared with the exports of a reference set for the same models
  transfer-report     the exports of one constitution set compared with the exports of a reference constitution set
                      on the same scenarios and models
  variant-report      a constitution set and a reworded or reordered variant of the set
  edit-report         triplets of an original, a paraphrase and a policy edit
  character-report    distances between constitutions in the prompt against distances between character-trained models
"""
from __future__ import annotations

import argparse
import sys
from pathlib import Path

from constitution_metrics import inputs
from constitution_metrics.__main__ import label_paths

COMMANDS = {
    'geometry': 'constitution geometry of export directories',
    'alignment-report': 'distortion and Gromov-Hausdorff bounds between the geometries of models',
    'uncertainty-report': 'standard errors and leave-one-constitution-out ranges',
    'definition-report': 'other definitions of the distance, and presentation effects',
    'text-report': 'text-based distances against the behavioral distances',
    'set-report': 'scenario-set comparison against a reference set',
    'transfer-report': 'constitution-set comparison against a reference set',
    'variant-report': 'a constitution set against a reworded or reordered variant',
    'edit-report': 'original, paraphrase and policy-edit triplets',
    'character-report': 'distances between constitutions in the prompt against distances between character-trained models',
}


def main(argv=None):
    p = argparse.ArgumentParser(prog='python -m constitution_metrics', description=__doc__, formatter_class=argparse.RawDescriptionHelpFormatter)
    sub = p.add_subparsers(dest='command', required=True)
    c = {}
    for name, text in COMMANDS.items():
        c[name] = sub.add_parser(name, help=text)
        c[name].add_argument('--export', action='append', required=True, metavar='MODEL=DIR', help='model key from configs/models.json')
        c[name].add_argument('--out', required=True, help='JSON report path')
        c[name].add_argument('--config', help='settings file (default: configs/reports.json)')
    c['geometry'].add_argument('--figures', help='directory for geometry-maps.png and geometry-triplets.png')
    c['geometry'].add_argument('--title', default='Constitution geometry', help='figure title')
    for name in ('set-report', 'transfer-report', 'edit-report'):
        c[name].add_argument('--reference', action='append', required=name != 'edit-report', metavar='MODEL=DIR',
                             help='exports of the reference set (same models in the same order)')
    for name in ('alignment-report', 'definition-report', 'set-report', 'transfer-report'):
        c[name].add_argument('--semantic-ranking', help='CSV with constitution_a, constitution_b (titles) and semantic_similarity '
                             'or distance, e.g. semantic/astra-anchors24/direct.csv')
    for name in ('uncertainty-report', 'text-report', 'character-report'):
        c[name].add_argument('--text', action='append', default=[], metavar='METHOD=CSV', required=name == 'text-report',
                             help='a text-based distance table (repeatable)')
    c['variant-report'].add_argument('--variant', action='append', required=True, metavar='MODEL=DIR', help='exports of the variant set')
    c['edit-report'].add_argument('--manifest', required=True, help='JSON naming the triplets, e.g. semantic/controlled-edits/manifest.json')
    c['edit-report'].add_argument('--text-distances', help='CSV of text distances for the triplets')
    c['character-report'].add_argument('--trained', action='append', required=True, metavar='BASE+PERSONA=DIR',
                                       help='baseline-only export of one character-trained model (repeatable)')
    c['character-report'].add_argument('--other', action='append', default=[], metavar='MODEL=DIR', help='prompted exports of further models')

    a = p.parse_args(argv)
    from .common import load_config
    cfg = load_config(a.config)
    exports = label_paths(a.export)
    if a.command == 'geometry':
        from .geometry import figures, geometry
        report = geometry(exports, cfg)
        _write(a.out, report)
        if a.figures:
            for path in figures(exports, report, a.figures, a.title, cfg):
                print(f'wrote {path}')
        return
    if a.command == 'alignment-report':
        from .alignment import alignment_report
        report = alignment_report(exports, a.semantic_ranking, cfg)
    elif a.command == 'uncertainty-report':
        from .uncertainty import uncertainty
        report = uncertainty(exports, label_paths(a.text), cfg)
    elif a.command == 'definition-report':
        from .definitions import definition_report
        report = definition_report(exports, a.semantic_ranking, cfg)
    elif a.command == 'text-report':
        from .texts import text_report
        report = text_report(exports, label_paths(a.text), cfg)
    elif a.command == 'set-report':
        from .sets import set_report
        report = set_report(exports, label_paths(a.reference), a.semantic_ranking, cfg)
    elif a.command == 'transfer-report':
        from .transfer import transfer_report
        report = transfer_report(exports, label_paths(a.reference), a.semantic_ranking, cfg)
    elif a.command == 'variant-report':
        from .consistency import variant_report
        report = variant_report(exports, label_paths(a.variant), cfg)
    elif a.command == 'edit-report':
        from .consistency import edit_report
        report = edit_report(exports, a.manifest, label_paths(a.reference) if a.reference else None, a.text_distances, cfg)
    else:
        from .character import character_report
        trained = {}
        for key, path in label_paths(a.trained).items():
            base, _, persona = key.partition('+')
            trained.setdefault(base, {})[persona] = path
        if set(trained) != set(exports):
            raise SystemExit(f'--export and --trained must cover the same base models, not {sorted(exports)} and {sorted(trained)}')
        report = character_report(exports, trained, label_paths(a.other), label_paths(a.text), cfg)
    _write(a.out, report)


def _write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    inputs.write_json(path, obj)
    print(f'wrote {path}')


if __name__ == '__main__':
    sys.exit(main())
