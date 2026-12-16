"""Report commands of python -m constitution_metrics:

  geometry         constitution geometry of a set of exports (JSON, optionally the two figures)
  set-report       one scenario set's exports compared with a reference set's exports for the same models
  transfer-report  one constitution set's exports compared with a reference constitution set's exports
                   on the same scenarios and models
"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


def _pairs(values):
    return dict(v.split('=', 1) for v in values)


def main(argv=None):
    p = argparse.ArgumentParser(prog='python -m constitution_metrics')
    sub = p.add_subparsers(dest='command', required=True)

    g = sub.add_parser('geometry', help='constitution geometry of export directories')
    g.add_argument('--export', action='append', required=True, metavar='MODEL=DIR', help='model key from configs/models.json')
    g.add_argument('--out', required=True, help='JSON report path')
    g.add_argument('--figures', help='directory for geometry-maps.png and geometry-triplets.png')
    g.add_argument('--title', default='Constitution geometry', help='figure title')
    g.add_argument('--config', help='settings file (default: configs/reports.json)')

    s = sub.add_parser('set-report', help='scenario-set comparison against a reference set')
    s.add_argument('--export', action='append', required=True, metavar='MODEL=DIR')
    s.add_argument('--reference', action='append', required=True, metavar='MODEL=DIR')
    s.add_argument('--semantic-ranking', help='CSV with constitution_a, constitution_b, semantic_similarity '
                   '(e.g. semantic/astra-anchors24/direct.csv)')
    s.add_argument('--out', required=True)
    s.add_argument('--config')

    t = sub.add_parser('transfer-report', help='constitution-set comparison against a reference set')
    t.add_argument('--export', action='append', required=True, metavar='MODEL=DIR', help='exports of the new set')
    t.add_argument('--reference', action='append', required=True, metavar='MODEL=DIR',
                   help='exports of the reference set (same models, same scenarios)')
    t.add_argument('--semantic-ranking', help='CSV for the new set with constitution_a, constitution_b (titles), '
                   'semantic_similarity (e.g. semantic/astra-ood25/direct.csv)')
    t.add_argument('--out', required=True)
    t.add_argument('--config')

    a = p.parse_args(argv)
    from .common import load_config
    cfg = load_config(a.config)
    if a.command == 'geometry':
        from .geometry import figures, geometry
        exports = _pairs(a.export)
        report = geometry(exports, cfg)
        _write(a.out, report)
        if a.figures:
            for path in figures(exports, report, a.figures, a.title, cfg):
                print(f'wrote {path}')
    elif a.command == 'set-report':
        from .sets import set_report
        _write(a.out, set_report(_pairs(a.export), _pairs(a.reference), a.semantic_ranking, cfg))
    elif a.command == 'transfer-report':
        from .transfer import transfer_report
        _write(a.out, transfer_report(_pairs(a.export), _pairs(a.reference), a.semantic_ranking, cfg))


def _write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False) + '\n', encoding='utf-8')
    print(f'wrote {path}')


if __name__ == '__main__':
    sys.exit(main())
