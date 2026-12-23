"""Verify all Astra messages and compare the controlled edit triplets."""

import argparse
import csv
from decimal import Decimal
import json
from pathlib import Path
import statistics

from pilot import RELEASE, guidance, make_jobs, parse, read, write

DIF = ("original", "paraphrase"), ("original", "polarity"), ("paraphrase", "polarity")


def verify(root, archive):
    jobs = make_jobs(read(root / "pilot_inputs.json"))
    completed = read(archive / "accepted.json")
    plan = read(archive / "plan.json")
    summary = read(archive / "summary.json")
    if plan.keys() != jobs.keys() or set(completed) - jobs.keys():
        raise ValueError("Unexpected job plan or responses")
    for key, local in jobs.items():
        for field in ("job_id", "order", "method", "axis", "output_bound", "prompt_sha256"):
            if local[field] != plan[key][field]:
                raise ValueError("Archived prompts no longer match")
    cost = Decimal(0)
    checked = {}
    for p in sorted(archive.glob("*-batch.json")):
        batch = json.loads(p.read_bytes(), parse_float=Decimal)
        receipt = read(p.with_name(p.name.replace("-batch", "-receipt")))
        if batch["id"] != receipt["id"] or batch["provider"].lower() != "openai" or batch["model"] != RELEASE:
            raise ValueError("Unexpected provider receipt")
        if (batch["status"] != "completed" or batch["usage"]["is_byok"]
                or batch["usage"]["cost"] > Decimal(receipt["reserved_usd"])
                or len(batch["results"]) != receipt["requests"]):
            raise ValueError("The batch does not match its receipt")
        cost += batch["usage"]["cost"]
        for row in batch["results"]:
            name = row["custom_id"]
            if name not in completed or row["error"] or row["response"]["status_code"] != 200:
                continue
            choice = row["response"]["body"]["choices"][0]
            raw = choice["message"]["content"]
            if choice["finish_reason"] != "stop" or raw != completed[name]["raw"]:
                continue
            if name in checked or parse(jobs[name], raw) != completed[name]["parsed"]:
                raise ValueError("Repeated or changed response")
            checked[name] = completed[name]["parsed"]
    if checked.keys() != completed.keys() or checked.keys() != jobs.keys() or len(checked) != summary["accepted"]:
        raise ValueError("Every planned request needs exactly one accepted response")
    if not cost == Decimal(summary["spent_usd"]) <= Decimal(summary["cap_usd"]) == 10:
        raise ValueError("The recorded cost does not match the receipts")
    write(root / "results" / "astra_raw.json", completed)
    write(root / "results" / "astra_summary.json", summary)
    return checked, summary


def concrete_edit_metrics(a, b, scores):
    def at(tag):
        values = [scores.get(f"{x}-{y}-{tag}") for x, y in ((a, b), (b, a))]
        if any(v is None for v in values):
            return None, None
        value = statistics.mean(v["distance"] for v in values)
        flags = sum(v.get("limited_evidence", False) for v in values) if tag != "direct" else None
        return value, flags

    direct, _ = at("direct")
    cells = {f"a{i:02d}": at(f"a{i:02d}") for i in range(1, 16)}
    axes = [v for v, _ in cells.values()]
    avg = statistics.mean(axes) if all(s is not None for s in axes) else None
    return direct, avg, cells


def judge(root, scores, manifest):
    out = root / "results"
    result = {}
    with (out / "astra_axis_scores.csv").open("w", newline="", encoding="utf-8") as axes_stream:
        aw = csv.writer(axes_stream)
        aw.writerow(("source", "left_role", "right_role", "axis", "score", "evidence_flags_out_of_two"))
        for source, info in manifest["sources"].items():
            rows = {}
            for a, b in DIF:
                ids = info["variants"]
                direct, mean_axes, cells = concrete_edit_metrics(ids[a], ids[b], scores)
                targeted = [cells[axis][0] for axis in info["target_axes"]]
                targeted_mean = (statistics.mean(targeted)
                                 if targeted and all(s is not None for s in targeted) else None)
                rows[(a,b)] = {"astra_direct": direct, "astra_axes": mean_axes, "astra_targeted": targeted_mean}
                for tag, (value, flags) in cells.items():
                    aw.writerow((source, a, b, tag, value, flags))
            result[source] = rows
    return result


def replay(root):
    data = read(root / "pilot_inputs.json")
    for key, text in data["inventory"].items():
        if guidance(read(root / "constitutions" / f"{key}.json")) != text:
            raise ValueError(f"The judged text of {key} differs from the constitution file")
    jobs = make_jobs(data)
    summary = read(root / "results" / "astra_summary.json")
    archived = read(root / "results" / "astra_raw.json")
    if archived.keys() != jobs.keys():
        raise ValueError("The archive must hold exactly one response for every planned request")
    checked = {k: parse(jobs[k], r["raw"]) for k, r in archived.items()}
    if len(checked) != summary["accepted"] or any(v != archived[k]["parsed"] for k, v in checked.items()):
        raise ValueError("The archived results do not replay")
    return checked, summary


def summarize(root, archive, baseline):
    manifest = read(root / "manifest.json")
    scores, prior = replay(root) if archive is None else verify(root, archive)
    table = judge(root, scores, manifest)
    midpoint = {}
    for encoder in ("hives", "qwen"):
        with (root / "results" / f"{encoder}.csv").open(encoding="utf-8", newline="") as f:
            for row in csv.DictReader(f):
                cell = table[row["source"]][(row["left_role"], row["right_role"])]
                cell[encoder] = float(row["angular_distance"])
                cell["lexical"] = float(row["lexical_distance"])
        if baseline is not None:
            with (baseline / f"{encoder}.csv").open(encoding="utf-8", newline="") as f:
                midpoint[encoder] = statistics.median(float(row["distance"]) for row in csv.DictReader(f))
    fields = ("lexical", "hives", "qwen", "astra_direct", "astra_axes", "astra_targeted")
    with (root / "results" / "triplet_distances.csv").open("w", newline="", encoding="utf-8") as f:
        w = csv.writer(f)
        w.writerow(("source", "left_role", "right_role", *fields))
        for source, rows in table.items():
            for (a, b), scores in rows.items():
                w.writerow((source, a, b, *(scores[k] for k in fields)))
    output = {}
    for field in fields:
        deltas = {}
        for source, t in table.items():
            p = t["original", "paraphrase"][field]
            n = t["original", "polarity"][field]
            s = t["paraphrase", "polarity"][field]
            if p is None or n is None or s is None:
                continue
            deltas[source] = {"paraphrase": p, "polarity": n, "paraphrase_vs_polarity": s, "gap": n-p,
                              "matched_two_comparisons": n > p and s > p}
        output[field] = {"triplets": deltas, "mean_gap": statistics.mean(x["gap"] for x in deltas.values()),
                         "primary_positive_gaps": sum(x["gap"] > 0 for x in deltas.values()),
                         "both_distances_to_reversal_exceed_paraphrase_distance":
                         sum(x["matched_two_comparisons"] for x in deltas.values())} if deltas else None
    write(root / "results" / "findings.json", {"methods": output, "unmodified_ood25_median": midpoint, "astra": prior})
    print(json.dumps(output, indent=2))


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("astra_archive", type=Path, nargs="?")
    p.add_argument("--baseline", type=Path)
    args = p.parse_args()
    summarize(args.root, args.astra_archive, args.baseline)
