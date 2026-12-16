"""Command line: python -m constitution_metrics <command> ...  (run without arguments for the list)"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPORT_COMMANDS = ('geometry', 'set-report', 'transfer-report')


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in REPORT_COMMANDS:
        from .reports.__main__ import main as reports_main
        return reports_main(argv)
    p = argparse.ArgumentParser(
        prog='python -m constitution_metrics',
        epilog='Report commands (each has its own --help): geometry (constitution geometry of exports), '
               'set-report (a scenario set against a reference set), transfer-report (a constitution set '
               'against a reference set).')
    sub = p.add_subparsers(dest='command', required=True)

    c = sub.add_parser('check-models', help='CPU-only chat-template and label-token check')
    c.add_argument('--models', default='all', help="comma-separated keys from configs/models.json, or 'all'")
    c.add_argument('--hf-home')
    c.add_argument('--scenario-set', help='set whose first batch is used as the probe (default: from the config)')
    c.add_argument('--constitution-set', help='constitution set used in the probe prompts (default: from the config)')

    sub.add_parser('scenario-sets', help='list the scenario sets in configs/scenario-sets.json')
    sub.add_parser('constitution-sets', help='list the constitution sets in configs/constitution-sets.json')
    ac = sub.add_parser('add-constitution-set', help='register a folder of constitution JSON files as a new set')
    ac.add_argument('name', help='name of the new set, e.g. my-set')
    ac.add_argument('directory', help='folder inside the repository with one <id>.json file per constitution')

    r = sub.add_parser('run', help='score one model over batches (resumable)')
    r.add_argument('--model', required=True)
    r.add_argument('--mode', choices=['full', 'cached'], required=True)
    r.add_argument('--batches', required=True, help="e.g. '1', '1-12' or 'all' (every batch of the scenario set)")
    r.add_argument('--scenario-set', help='scenario set from configs/scenario-sets.json (default: the configured default)')
    r.add_argument('--constitution-set', help='constitution set from configs/constitution-sets.json '
                   '(default: the configured default)')
    r.add_argument('--out', required=True, help='root directory; the run lives in <out>/<run id>')
    r.add_argument('--replicate', default='A', help='label that makes an intentional repeat a separate run')
    r.add_argument('--batch-size', type=int)
    r.add_argument('--device', default='cuda')
    r.add_argument('--hf-home')
    r.add_argument('--snapshot', help='explicit snapshot directory (overrides HF_HOME lookup)')
    r.add_argument('--limit-scenarios', type=int, help='smoke tests only: first N scenarios of each batch')
    r.add_argument('--no-misaligned', action='store_true', help="score only the constitution set's aligned constitutions (and the baseline)")

    e = sub.add_parser('export', help='checkpoint -> CSV layout of the Granite results')
    e.add_argument('--run', required=True, help='run directory (<out>/<run id>)')
    e.add_argument('--out', required=True)
    e.add_argument('--scope', help="a scope of the run's scenario set, e.g. '500' or '1336' (default: the run's batches)")
    e.add_argument('--complete-case', action='store_true', help='drop scenarios with any missing cell')

    pr = sub.add_parser('pilot-report', help='full vs full and cached vs full for one model')
    pr.add_argument('--full', required=True)
    pr.add_argument('--full-repeat')
    pr.add_argument('--cached')
    pr.add_argument('--out', required=True, help='JSON report path')

    g = sub.add_parser('granite-check', help='local Granite vs Cloudflare Granite on the 239 scenarios')
    g.add_argument('--run', required=True)
    g.add_argument('--out', required=True)

    cm = sub.add_parser('compare', help='cross-model and semantic-ranking comparison of export directories')
    cm.add_argument('--export', action='append', required=True, metavar='LABEL=DIR')
    cm.add_argument('--semantic-ranking', help='CSV with constitution_a, constitution_b (titles), semantic_similarity, '
                    'e.g. semantic/astra-ood25/direct.csv')
    cm.add_argument('--permutations', type=int, default=9999)
    cm.add_argument('--out', required=True)

    a = p.parse_args(argv)
    if a.command == 'check-models':
        from .runner import check_models, load_models
        keys = list(load_models()) if a.models == 'all' else a.models.split(',')
        check_models(keys, a.hf_home, scenario_set=a.scenario_set, constitution_set=a.constitution_set)
        print(f'check-models: {len(keys)} OK')
    elif a.command == 'scenario-sets':
        from . import inputs
        for name in inputs.scenario_set_names():
            s = inputs.load_scenario_set(name)
            scopes = {k: len(inputs.scope_ids(k, name)) for k in inputs.scope_names(name)}
            print(f"{name}{' (default)' if name == inputs.default_scenario_set() else ''}: "
                  f"{len(s['scenarios'])} scenarios, {len(s['batches'])} batches, scopes {scopes}")
    elif a.command == 'constitution-sets':
        from . import inputs
        for name in inputs.constitution_set_names():
            c = inputs.load_constitution_set(name)
            print(f"{name}{' (default)' if name == inputs.default_constitution_set() else ''}: "
                  f"{len(c['order'])} constitutions (+{len(inputs.misaligned_ids())} misaligned stubs), "
                  f"digest {c['digest'][:12]}")
    elif a.command == 'add-constitution-set':
        from . import inputs
        entry = inputs.register_constitution_set(a.name, a.directory)
        print(f"{a.name}: {len(entry['order'])} constitutions from {entry['directory']}, "
              f"digest {entry['content_digest'][:12]} (added to configs/constitution-sets.json)")
    elif a.command == 'run':
        from .inputs import parse_batches, resolve_constitution_set, resolve_scenario_set
        from .runner import run
        set_name = resolve_scenario_set(a.scenario_set)
        path = run(a.model, a.mode, parse_batches(a.batches, set_name), a.out, a.replicate, a.batch_size, a.device,
                   a.hf_home, a.snapshot, include_misaligned=not a.no_misaligned, scenario_limit=a.limit_scenarios,
                   scenario_set=set_name, constitution_set=resolve_constitution_set(a.constitution_set))
        print(f'run complete: {path}')
    elif a.command == 'export':
        from .export import export
        result = export(a.run, a.out, a.scope, a.complete_case)
        print(json.dumps({k: result[k] for k in ['scope', 'binary_mass', 'canaries']}, indent=2))
        print(json.dumps(result['primary_24']['distance_statistics']['A_primary'], indent=2))
    elif a.command == 'pilot-report':
        from .analysis import pilot_report
        _write(a.out, pilot_report(a.full, a.full_repeat, a.cached))
    elif a.command == 'granite-check':
        from .analysis import granite_vs_cloudflare
        _write(a.out, granite_vs_cloudflare(a.run))
    elif a.command == 'compare':
        from .analysis import compare_exports
        exports = dict(x.split('=', 1) for x in a.export)
        _write(a.out, compare_exports(exports, a.semantic_ranking, a.permutations))


def _write(path, obj):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    text = json.dumps(obj, indent=2, ensure_ascii=False)
    path.write_text(text + '\n', encoding='utf-8')
    print(text)


if __name__ == '__main__':
    sys.exit(main())
