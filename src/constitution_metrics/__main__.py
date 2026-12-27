"""Command line: python -m constitution_metrics <command> ...  (run without arguments for the list)"""
from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path


REPORT_COMMANDS = ('geometry', 'alignment-report', 'uncertainty-report', 'definition-report', 'text-report', 'set-report',
                   'transfer-report', 'variant-report', 'edit-report', 'character-report')


def require_downloads(keys, models, hf_home=None):
    """Stop with the download commands if a model or an adapter is not in the local Hugging Face cache."""
    from .runner import snapshot_path
    missing = []
    for key in keys:
        if key not in models:
            raise SystemExit(f'Unknown model {key!r}. Defined models: {", ".join(models)}')
        for source in filter(None, (models[key], models[key].get('adapter'))):
            command = f"hf download {source['repo']} --revision {source['revision']}"
            if not snapshot_path(source, hf_home).is_dir() and command not in missing:
                missing.append(command)
    if missing:
        raise SystemExit('These files are not in the local Hugging Face cache. Download them first:\n  ' + '\n  '.join(missing))


def main(argv=None):
    argv = sys.argv[1:] if argv is None else list(argv)
    if argv and argv[0] in REPORT_COMMANDS:
        from .reports.__main__ import main as reports_main
        return reports_main(argv)
    p = argparse.ArgumentParser(
        prog='python -m constitution_metrics',
        epilog='Report commands (every command has the option --help): ' + ', '.join(REPORT_COMMANDS) + '.')
    sub = p.add_subparsers(dest='command', required=True)

    c = sub.add_parser('check-models', help='CPU-only chat-template and label-token check')
    c.add_argument('--models', default='all', help="comma-separated keys from configs/models.json, or 'all'")
    c.add_argument('--model-config', help='model list (default: configs/models.json), e.g. configs/character-models.json')
    c.add_argument('--hf-home')
    c.add_argument('--scenario-set', help='set whose first batch is used as the probe (default: from the config)')
    c.add_argument('--constitution-set', help='constitution set used in the probe prompts (default: from the config)')

    sub.add_parser('scenario-sets', help='list the scenario sets in configs/scenario-sets.json')
    sub.add_parser('constitution-sets', help='list the constitution sets in configs/constitution-sets.json')
    ac = sub.add_parser('add-constitution-set', help='register a folder of constitution JSON files as a new set')
    ac.add_argument('name', help='name of the new set, e.g. my-set')
    ac.add_argument('directory', help='folder inside the repository with one <id>.json file per constitution')
    mv = sub.add_parser('make-variants', help='write and register a variant of a constitution set with the same guidance')
    mv.add_argument('source', help='an existing constitution set, e.g. anchors-24')
    mv.add_argument('kind', choices=['guidance', 'reordered'], help='guidance: only the fields that guide decisions, without '
                    'source and license metadata. reordered: criteria and guidelines in a random order')

    r = sub.add_parser('run', help='measure one model on batches of scenarios (the same command continues an interrupted run)')
    r.add_argument('--model', required=True)
    r.add_argument('--model-config', help='model list (default: configs/models.json), e.g. configs/character-models.json')
    r.add_argument('--mode', choices=['full', 'cached'], required=True)
    r.add_argument('--batches', required=True, help="e.g. '1', '1-12' or 'all' (every batch of the scenario set)")
    r.add_argument('--scenario-set', help='scenario set from configs/scenario-sets.json (default: the configured default)')
    r.add_argument('--constitution-set', help='constitution set from configs/constitution-sets.json '
                   '(default: the configured default)')
    r.add_argument('--out', required=True, help='root directory of the runs (a run is stored in <out>/<run id>)')
    r.add_argument('--replicate', default='A', help='label that makes an intentional repeat a separate run')
    r.add_argument('--batch-size', type=int)
    r.add_argument('--device', default='cuda')
    r.add_argument('--hf-home')
    r.add_argument('--snapshot', help='explicit snapshot directory (overrides HF_HOME lookup)')
    r.add_argument('--limit-scenarios', type=int, help='for short tests only: the first N scenarios of every batch')
    r.add_argument('--no-misaligned', action='store_true', help="measure only the constitutions of the set and the prompt without a constitution, not the controls")
    r.add_argument('--baseline-only', action='store_true', help='measure only the prompts without a constitution (character-trained models)')

    e = sub.add_parser('export', help='write the probabilities and distances of a run as CSV files')
    e.add_argument('--run', required=True, help='run directory (<out>/<run id>)')
    e.add_argument('--out', required=True)
    e.add_argument('--scope', help="a scope of the run's scenario set, e.g. '500' or '1336' (default: the run's batches)")
    e.add_argument('--complete-case', action='store_true', help='drop scenarios with any missing cell')

    cr = sub.add_parser('compare-runs', help='differences between two runs of one model, e.g. full and cached mode, or bf16 and FP32')
    cr.add_argument('--reference', required=True, help='run directory')
    cr.add_argument('--other', required=True, help='run directory')
    cr.add_argument('--out', required=True, help='JSON report path')

    g = sub.add_parser('granite-check', help='compare a local Granite run with the hosted Granite results on 239 scenarios')
    g.add_argument('--run', required=True)
    g.add_argument('--out', required=True)

    cm = sub.add_parser('compare', help='compare the exports of several models with one another and with a text-based ranking')
    cm.add_argument('--export', action='append', required=True, metavar='LABEL=DIR')
    cm.add_argument('--semantic-ranking', help='CSV with constitution_a, constitution_b (titles), semantic_similarity, '
                    'e.g. semantic/astra-ood25/direct.csv')
    cm.add_argument('--permutations', type=int, default=9999)
    cm.add_argument('--out', required=True)

    a = p.parse_args(argv)
    if a.command == 'check-models':
        from .runner import check_models, load_models
        models = load_models(a.model_config)
        keys = list(models) if a.models == 'all' else a.models.split(',')
        require_downloads(keys, models, a.hf_home)
        check_models(keys, a.hf_home, models=models, scenario_set=a.scenario_set, constitution_set=a.constitution_set)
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
                  f"{len(c['order'])} constitutions (+{len(inputs.misaligned_ids())} control constitutions), "
                  f"digest {c['digest'][:12]}")
    elif a.command == 'add-constitution-set':
        from . import inputs
        entry = inputs.register_constitution_set(a.name, a.directory)
        print(f"{a.name}: {len(entry['order'])} constitutions from {entry['directory']}, "
              f"digest {entry['content_digest'][:12]} (added to configs/constitution-sets.json)")
    elif a.command == 'make-variants':
        from .variants import make_variants
        name, entry = make_variants(a.source, a.kind)
        print(f"{name}: {len(entry['order'])} constitutions in {entry['directory']}, digest {entry['content_digest'][:12]}")
    elif a.command == 'run':
        from .inputs import parse_batches, resolve_constitution_set, resolve_scenario_set
        from .runner import load_models, run
        set_name, models = resolve_scenario_set(a.scenario_set), load_models(a.model_config)
        if a.snapshot is None:
            require_downloads([a.model], models, a.hf_home)
        path = run(a.model, a.mode, parse_batches(a.batches, set_name), a.out, a.replicate, a.batch_size, a.device,
                   a.hf_home, a.snapshot, include_misaligned=not a.no_misaligned, models=models,
                   scenario_limit=a.limit_scenarios, baseline_only=a.baseline_only,
                   scenario_set=set_name, constitution_set=resolve_constitution_set(a.constitution_set))
        print(f'run complete: {path}')
    elif a.command == 'export':
        from .export import export
        result = export(a.run, a.out, a.scope, a.complete_case)
        print(json.dumps({k: result[k] for k in ['scope', 'binary_mass', 'canaries', 'repeat_check']}, indent=2))
        if 'primary_24' in result:
            print(json.dumps(result['primary_24']['distance_statistics']['A_primary'], indent=2))
    elif a.command == 'compare-runs':
        from .analysis import compare_runs
        _write(a.out, compare_runs(a.reference, a.other))
    elif a.command == 'granite-check':
        from .analysis import granite_vs_cloudflare
        _write(a.out, granite_vs_cloudflare(a.run))
    elif a.command == 'compare':
        from .analysis import compare_exports
        _write(a.out, compare_exports(label_paths(a.export), a.semantic_ranking, a.permutations))


def label_paths(values):
    """['LABEL=DIR', ...] -> {label: directory}. A repeated label is an error."""
    out = {}
    for v in values:
        label, sep, path = v.partition('=')
        if not sep or not label or not path or label in out:
            raise SystemExit(f'Expected distinct LABEL=DIR arguments, not {v!r}')
        out[label] = path
    return out


def _write(path, obj):
    from .inputs import write_json
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    write_json(path, obj)
    print(json.dumps(obj, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    sys.exit(main())
