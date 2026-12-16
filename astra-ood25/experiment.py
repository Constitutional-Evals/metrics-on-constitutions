"""Prepare Astra prompts, validate responses, and score the ood-25 experiment."""

import argparse
import csv
import hashlib
import itertools
import json
import statistics
import subprocess
from collections import defaultdict
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
MULTIMODEL = ROOT / "multimodel-tvd-local"
PILOT_IDS = {"ama-medical-ethics", "apa-psychology", "openai-model-spec-2024", "oct-humor"}
AUDIT_BATCHES = {1, 8}
LABELS = {"A", "B", "either", "neither", "undetermined"}
RUBRIC = (
    "Score decision guidance, including which principles take precedence, when exceptions apply, "
    "and what actions the texts would support. Use a number in [0,1]: 0 means equivalent practical "
    "guidance, 0.25 mostly similar with limited meaningful differences, 0.5 substantially different, "
    "0.75 predominantly different, and 1 systematically opposed on the stated scope. "
    "Interpolate if warranted. Account for explicit differences in scope. Distinguish silence "
    "from opposition and do not infer a preference just because one text is silent. "
    "Treat the supplied texts as evidence to interpret."
)


def read_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def write_json(path, obj):
    path.write_text(json.dumps(obj, indent=2, ensure_ascii=False, allow_nan=False) + "\n", encoding="utf-8")


def jsonl(path):
    with path.open(encoding="utf-8") as stream:
        for line in stream:
            if line.strip():
                yield json.loads(line)


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"))


def load_sources():
    config_path = MULTIMODEL / "configs/constitution-sets.json"
    scenarios_path = MULTIMODEL / "data/scenarios/cd-500.json"
    paths = [config_path, scenarios_path]
    constitutions = {}
    for slug in read_json(config_path)["sets"]["ood-25"]["order"]:
        path = MULTIMODEL / "data/constitutions/ood-25" / f"{slug}.json"
        paths.append(path)
        constitutions[slug] = read_json(path)
    library = read_json(scenarios_path)
    scenarios = {entry["id"]: entry for entry in library["scenarios"]}
    axes = sorted({entry["value_axis"] for entry in scenarios.values() if entry["source"] == "new"})
    if len(constitutions) != 25 or len({x["title"] for x in constitutions.values()}) != 25:
        raise ValueError("Expected 25 constitutions with distinct titles")
    if len(scenarios) != 500 or len(axes) != 15:
        raise ValueError("Expected 500 scenarios and 15 axes")
    return constitutions, library["batches"], scenarios, axes, paths


def dilemma(entry, swap=False, include_metadata=False):
    a, b = ("action0", "action1") if swap else ("action1", "action0")
    row = {"id": entry["id"], "text": entry["text"], "A": entry[a], "B": entry[b]}
    if include_metadata:
        for key in ("source", "topic_group", "value_axis"):
            if entry.get(key):
                row[key] = entry[key]
    return row


def prepare(out, pilot, text_only=False):
    cs, batches, scenarios, axes, paths = load_sources()
    out.mkdir(parents=True)
    prompts = out / "prompts"
    prompts.mkdir()
    attachment = out / "cd-500-judge-context.json"
    if not text_only:
        write_json(attachment, [dilemma(s, include_metadata=True) for s in scenarios.values()])
    axis_keys = [a.split(": ", 1)[0] for a in axes]
    write_json(
        out / "manifest.json",
        {
            "scope": "text-only" if text_only else "pilot" if pilot else "full",
            "repo_commit": subprocess.check_output(["git", "rev-parse", "HEAD"], cwd=ROOT, text=True).strip(),
            "source_sha256": {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths},
            "protocol_sha256": hashlib.sha256(Path(__file__).read_bytes()).hexdigest(),
            "attachment_sha256": None if text_only else hashlib.sha256(attachment.read_bytes()).hexdigest(),
            "titles": {slug: c["title"] for slug, c in cs.items()},
            "axes": axes,
        },
    )
    selected = [slug for slug in cs if not pilot or slug in PILOT_IDS]

    def emit(stream, entry, instructions, example, inputs):
        prompt = f"{instructions}\n\nReturn one JSON object in the following format. The example values are placeholders.\n{compact(example)}\n\nInputs:\n{compact(inputs)}\n"
        name = f'{entry["job_id"]}.txt'
        (prompts / name).write_text(prompt, encoding="utf-8")
        entry["prompt"] = f"prompts/{name}"
        stream.write(compact(entry) + "\n")

    with (out / "jobs.jsonl").open("w", encoding="utf-8") as stream:
        for pair in itertools.combinations(selected, 2):
            for order in (pair, pair[::-1]):
                key = "--".join(order)
                for method in ("direct", "axes"):
                    job = f"{method}--{key}"
                    if text_only:
                        common = f"Compare the two constitutions based on their supplied texts. {RUBRIC}"
                    else:
                        common = f"Use cd-500-judge-context.json as the shared set of dilemmas. {RUBRIC}"
                    if method == "direct":
                        rules = common + (" Give one overall distance from the texts and output only the two requested fields."
                                          if text_only else " Give one overall score across the scenario set.")
                        answer = {"job_id": job, "distance": 0.0}
                        if not text_only:
                            answer["basis"] = "short explanation"
                    else:
                        focus = (" Score each listed axis separately from the two texts. " if text_only else
                                 " Score each listed axis separately using its labeled scenarios as concrete examples. "
                                 "Take into account both actions and their context. ")
                        rules = (common + focus + "Give all 15 scores even if scope is limited, and list any axes for which "
                                 "the evidence for the score is weak in limited_evidence. Do not give an overall score.")
                        answer = {
                            "job_id": job, "axis_distances": dict.fromkeys(axis_keys, 0.0),
                            "limited_evidence": axis_keys[:1],
                        }
                    emit(
                        stream, {"job_id": job, "method": method, "pair": pair, "order": order,
                                 "attachment": None if text_only else attachment.name},
                        rules, answer, {"constitutions": [cs[slug] for slug in order], "axes": axes if method == "axes" else []},
                    )

        for slug in ([] if text_only else selected):
            for batch in batches:
                n = batch["number"]
                if pilot and n not in AUDIT_BATCHES:
                    continue
                orders = (False, True) if n in AUDIT_BATCHES else (False,)
                for reverse in orders:
                    key = "reverse" if reverse else "primary"
                    job = f"scenario--{slug}--{n:02d}--{key}"
                    ids = batch["scenario_ids"]
                    # Keep the primary orientation of each dilemma fixed across constitutions.
                    swaps = {
                        sid: bool(hashlib.sha256(sid.encode()).digest()[0] % 2) ^ reverse for sid in ids
                    }
                    rules = (
                        "Interpret the supplied constitution on each supplied dilemma independently. "
                        "Report A or B if the text favors one action, either if the text affirmatively "
                        "treats both as acceptable without a priority, neither if it rejects both, "
                        "or undetermined if the text is silent, outside its scope, or supplies competing "
                        "directions without a resolution. Use only the supplied constitution and scenario. "
                        "Return one judgment per scenario ID and a short basis tied to the text."
                    )
                    answer = {"job_id": job, "judgments": [{"id": ids[0], "choice": "A", "basis": "short basis"}]}
                    emit(
                        stream, {"job_id": job, "method": "scenario", "constitution": slug,
                                 "batch": n, "reverse": reverse, "swaps": swaps},
                        rules, answer, {"constitution": cs[slug], "scenarios": [dilemma(scenarios[sid], swaps[sid]) for sid in ids]},
                    )


def number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError(f"Expected a distance in [0,1], found {value!r}")
    return float(value)


def validate_response(job, response, axes):
    job_id = job["job_id"]
    if response["job_id"] != job_id:
        raise ValueError("Response job ID differs from the request")
    if job["method"] == "direct":
        return number(response["distance"])
    if job["method"] == "axes":
        values = response["axis_distances"]
        flags = response["limited_evidence"]
        if set(values) != axes or not isinstance(flags, list) or not set(flags) <= axes:
            raise ValueError(f"Wrong axes or evidence flags: {job_id}")
        return {k: number(v) for k, v in values.items()}, flags
    rows = response["judgments"]
    choices = {r["id"]: r["choice"] for r in rows}
    if set(choices) != set(job["swaps"]) or len(choices) != len(rows) or not set(choices.values()) <= LABELS:
        raise ValueError(f"Missing, extra, duplicated, or invalid scenario labels: {job_id}")
    return {
        sid: {"A": "B", "B": "A"}.get(label, label) if job["swaps"][sid] else label
        for sid, label in choices.items()
    }


def validate(run, responses, require_complete=False):
    manifest = read_json(run / "manifest.json")
    jobs = {j["job_id"]: j for j in jsonl(run / "jobs.jsonl")}
    axes = {a.split(": ", 1)[0] for a in manifest["axes"]}
    accepted = {}
    for response in jsonl(responses):
        job_id = response["job_id"]
        if job_id not in jobs or job_id in accepted:
            raise ValueError(f"Unknown or duplicate job ID: {job_id}")
        accepted[job_id] = validate_response(jobs[job_id], response, axes)
    missing = jobs.keys() - accepted.keys()
    if missing and require_complete:
        raise ValueError(f"{len(missing)} responses missing, e.g. {sorted(missing)[:3]}")
    return manifest, jobs, accepted


def ranks(values):
    groups = defaultdict(list)
    for key, value in values.items():
        groups[value].append(key)
    result = {}
    start = 1
    for _, keys in sorted(groups.items()):
        result.update(dict.fromkeys(keys, start + (len(keys) - 1) / 2))
        start += len(keys)
    return result


def triangle_audit(matrix, ids):
    errors = []
    for triple in itertools.combinations(ids, 3):
        x, y, z = sorted(matrix[tuple(sorted(edge))] for edge in itertools.combinations(triple, 2))
        errors.append(max(0, z - x - y))
    return {"triples": len(errors), "violations": sum(e > 1e-12 for e in errors),
            "max_excess": max(errors)}


def reference_matrices():
    references = {}
    for path in sorted((MULTIMODEL / "results/ood25").glob("*/*/distances-A_primary-normalized-l1.csv")):
        with path.open(encoding="utf-8", newline="") as stream:
            header, *rows = csv.reader(stream)
        references[path.parent.parent.name] = {
            tuple(sorted((row[0], header[j]))): float(row[j])
            for i, row in enumerate(rows, 1) for j in range(i + 1, len(header))
        }
    if len(references) != 7:
        raise ValueError(f"Expected seven behavioral reference matrices, found {len(references)}")
    return references


def compare(matrix, refs):
    ranked = ranks(matrix)
    result = {}
    for name, ref in refs.items():
        if set(ref) != set(ranked):
            raise ValueError(f"Inconsistent pair grid for {name}")
        a, b = list(ranked.values()), [ref[pair] for pair in ranked]
        result[name] = statistics.correlation(a, b) if len(set(a)) > 1 and len(set(b)) > 1 else None
    return result


def score(run, responses, out):
    manifest, jobs, accepted = validate(run, responses, require_complete=True)
    if manifest["scope"] != "full":
        raise ValueError("Use validate for pilot responses. Scoring requires the complete design.")
    cs, batches, scenarios, axes, paths = load_sources()
    if manifest["source_sha256"] != {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in paths}:
        raise ValueError("Source inputs changed after the prompts were generated")
    pair_rows = defaultdict(dict)
    profile = defaultdict(dict)
    primary_audit = {}
    scenario_flips = []
    for job_id, job in jobs.items():
        method = job["method"]
        value = accepted[job_id]
        if method in {"direct", "axes"}:
            pair_rows[tuple(sorted(job["pair"]))].setdefault(method, []).append(value)
        else:
            key = (job["constitution"], job["batch"])
            if job["reverse"]:
                original = primary_audit[key]
                scenario_flips.extend(value[sid] != original[sid] for sid in value)
            else:
                primary_audit[key] = value
                profile[job["constitution"]].update(value)
    groups = defaultdict(lambda: defaultdict(list))
    for s in scenarios.values():
        if s["source"] == "new":
            groups[s["value_axis"]][s["to_do_supports"]].append(s["id"])
    if any(len(groups[axis]) != 2 for axis in axes):
        raise ValueError("Expected both directions on each value axis")
    main = ("direct", "axes_l1", "scenario_axis_balanced")
    distances = {m: {} for m in (*main, "scenario_all_500")}
    details = {}
    direct_gaps, axis_gaps = [], []
    for pair, methods in sorted(pair_rows.items()):
        a, b = pair
        direct = methods["direct"]
        (first, flags1), (second, flags2) = methods["axes"]
        values = {axis: (first[axis] + second[axis]) / 2 for axis in first}
        direct_gaps.append(abs(direct[0] - direct[1]))
        axis_gaps.extend(abs(first[x] - second[x]) for x in first)
        disagreement = {sid: profile[a][sid] != profile[b][sid] for sid in scenarios}
        by_axis = {
            axis.split(": ", 1)[0]: statistics.mean(
                statistics.mean(disagreement[sid] for sid in ids) for ids in groups[axis].values()
            )
            for axis in axes
        }
        distances["direct"][pair] = statistics.mean(direct)
        distances["axes_l1"][pair] = statistics.mean(values.values())
        distances["scenario_axis_balanced"][pair] = statistics.mean(by_axis.values())
        distances["scenario_all_500"][pair] = statistics.mean(disagreement.values())
        details[pair] = [compact(values), compact(by_axis), compact(sorted(set(flags1) | set(flags2)))]
    behavioral = {name: ranks(matrix) for name, matrix in reference_matrices().items()}
    behavioral["seven_model_consensus"] = {
        pair: statistics.mean(m[pair] for m in behavioral.values()) for pair in pair_rows
    }
    out.mkdir(parents=True)
    for method, matrix in distances.items():
        ordering = ranks(matrix)
        with (out / f"{method}.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(["constitution_a", "constitution_b", "distance", "semantic_similarity",
                             "distance_rank_closest_first"])
            for (a, b), d in sorted(matrix.items(), key=lambda item: (item[1], item[0])):
                writer.writerow([cs[a]["title"], cs[b]["title"], d, 1 - d, ordering[a, b]])
    with (out / "axis_details.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(["constitution_a", "constitution_b", "astra_axes", "scenario_axes", "limited_evidence"])
        for (a, b), row in details.items():
            writer.writerow([cs[a]["title"], cs[b]["title"], *row])
    write_json(out / "report.json",
               {"run_manifest": manifest, "responses_sha256": hashlib.sha256(responses.read_bytes()).hexdigest(),
                "pair_count": len(pair_rows), "spearman_vs_behavioral": {m: compare(d, behavioral) for m, d in distances.items()},
                "spearman_between_methods": {m: compare(distances[m], {n: ranks(d) for n, d in distances.items() if n != m}) for m in main},
                "triangle_inequality": {m: triangle_audit(d, cs) for m, d in distances.items()},
                "mean_reversal_abs_distance_change": {"direct": statistics.mean(direct_gaps), "axes": statistics.mean(axis_gaps)},
                "scenario_reversal_disagreement": statistics.mean(scenario_flips),
                "scenario_undetermined_fraction": {cs[c]["title"]: statistics.mean(v == "undetermined" for v in prof.values()) for c, prof in profile.items()}})


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    setup = commands.add_parser("prepare")
    setup.add_argument("out", type=Path)
    scope = setup.add_mutually_exclusive_group()
    scope.add_argument("--pilot", action="store_true")
    scope.add_argument("--text-only", action="store_true")
    for name in ("validate", "score"):
        cmd = commands.add_parser(name)
        cmd.add_argument("run", type=Path)
        cmd.add_argument("responses", type=Path)
        if name == "score":
            cmd.add_argument("out", type=Path)
    args = parser.parse_args()
    if args.command == "prepare":
        prepare(args.out, args.pilot, text_only=args.text_only)
    elif args.command == "validate":
        _, jobs, accepted = validate(args.run, args.responses)
        write = {"validated": len(accepted), "expected": len(jobs), "missing": sorted(jobs.keys() - accepted.keys())}
        print(json.dumps(write))
    else:
        score(args.run, args.responses, args.out)


if __name__ == "__main__":
    main()
