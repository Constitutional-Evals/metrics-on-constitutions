"""Select frozen Granite anchors while reusing the original OOD text protocol."""

import argparse
import csv
import hashlib
import json
from pathlib import Path

import experiment
import score_text

ROOT = experiment.ROOT
MULTIMODEL = experiment.MULTIMODEL
GRANITE = ROOT / "behavioral-tvd-granite-anchor/configs/granite-exploratory-approved.json"
TITLES = MULTIMODEL / "results/main500/phi-4/cached-A-b1-25/constitutions.csv"
CD500 = MULTIMODEL / "data/scenarios/cd-500.json"
GRANITE_DIGEST = "03473f2875b447f77273de536b3b8af4c9d94293380a5cabe8b2cd0a1bf5fd9e"
OOD_PROTOCOL_SHA256 = "8c88db6d073cc172cb1937bf0daef599df10ce61c5cc2ebaea5889ea8b157650"


def sources():
    frozen = experiment.read_json(GRANITE)
    digest = hashlib.sha256(json.dumps(frozen, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if digest != GRANITE_DIGEST:
        raise ValueError("Granite manifest digest mismatch")
    constitutions = {k: frozen["constitutions"][k] for k in frozen["constitution_order"]}
    with TITLES.open(encoding="utf-8", newline="") as stream:
        export_titles = {row["id"]: row["full_name"] for row in csv.DictReader(stream)}
    if len(constitutions) != 24 or {k: v["title"] for k, v in constitutions.items()} != export_titles:
        raise ValueError("Frozen titles did not match the Phi-4 cd-500 export")
    library = experiment.read_json(CD500)
    scenarios = {x["id"]: x for x in library["scenarios"]}
    axes = sorted({v["value_axis"] for v in scenarios.values() if v["source"] == "new"})
    if len(scenarios) != 500 or len(axes) != 15:
        raise ValueError("Unexpected cd-500 scenario or axis count")
    return constitutions, library["batches"], scenarios, axes, [GRANITE, TITLES, CD500]


def references():
    values = {}
    for p in sorted((MULTIMODEL / "results/main500").glob("*/*/distances-A_primary-normalized-l1.csv")):
        with p.open(encoding="utf-8", newline="") as stream:
            header, *rows = csv.reader(stream)
        values[p.parent.parent.name] = {
            tuple(sorted((row[0], header[j]))): float(row[j])
            for i, row in enumerate(rows, 1) for j in range(i + 1, len(header))
        }
    if len(values) != 7 or any(len(m) != 276 for m in values.values()):
        raise ValueError("Expected seven complete 24-constitution cd-500 reference matrices")
    return values


def prepare(out):
    if hashlib.sha256(Path(experiment.__file__).read_bytes()).hexdigest() != OOD_PROTOCOL_SHA256:
        raise ValueError("Prompt generator differs from the OOD experiment")
    experiment.load_sources = sources
    experiment.prepare(out, pilot=False, text_only=True)


def score(run, responses, out):
    score_text.load_sources = sources
    score_text.reference_matrices = references
    score_text.scoring(run, responses, out)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    subs = parser.add_subparsers(dest="action", required=True)
    build = subs.add_parser("prepare")
    build.add_argument("out", type=Path)
    analyze = subs.add_parser("score")
    analyze.add_argument("run", type=Path)
    analyze.add_argument("responses", type=Path)
    analyze.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.action == "prepare":
        prepare(args.out)
    else:
        score(args.run, args.responses, args.out)
