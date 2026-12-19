"""Replay the separate-axis responses and compare the anchor geometries."""

import argparse
import collections
import csv
import gzip
import io
import itertools
import json
from pathlib import Path
import statistics
import subprocess

import numpy as np
from scipy.stats import kendalltau, rankdata, spearmanr

from axis_sessions import ROOT, SEEDS, parse, read, source, write


def csv_rows(path):
    with path.open(newline="", encoding="utf-8") as stream:
        return list(csv.DictReader(stream))


def csv_write(path, header, rows):
    with path.open("w", newline="", encoding="utf-8") as stream:
        w = csv.writer(stream)
        w.writerow(header)
        w.writerows(rows)


def load_raw(path):
    with gzip.open(path, "rt", encoding="utf-8") as stream:
        return [json.loads(line) for line in stream]


def archive_matrix(plan, records):
    docs, axes = source()
    ids = sorted(docs)
    axis_keys = [x.split(":", 1)[0] for x in axes]
    edges = list(itertools.combinations(ids, 2))
    expected = {(seed, axis) for seed in SEEDS for axis in axis_keys}
    if len(records) != len(plan) or len(records) != len(expected):
        raise ValueError("Expected one complete matrix per axis and permutation")
    answers, orientations, flags = {}, {}, {}
    for row in records:
        job = plan[row["job_id"]]
        seed, axis, order = job["seed"], job["axis"], job["order"]
        if (seed, axis) not in expected or (seed, axis) in answers or sorted(order) != ids:
            raise ValueError("Bad axis grid or invalid inventory")
        values, weak = {}, {}
        for i, j, score, flag in parse(row["content"]):
            key = tuple(sorted((order[i-1], order[j-1])))
            values[key] = score
            weak[key] = flag
            first = orientations.setdefault((seed, key), order[i-1])
            if first != order[i-1]:
                raise ValueError("Axis sessions have different inventory orders for the same seed")
        if set(values) != set(edges):
            raise ValueError("Bad pair grid")
        answers[seed, axis], flags[seed, axis] = values, weak
    axes_by_seed = {seed: np.asarray([[answers[seed, a][pair] for a in axis_keys] for pair in edges]) for seed in SEEDS}
    weak_by_seed = {seed: np.asarray([[flags[seed, a][pair] for a in axis_keys] for pair in edges]) for seed in SEEDS}
    return ids, docs, edges, axis_keys, axes_by_seed, weak_by_seed, orientations


def behavior(edges):
    refs = {}
    prefix = "results/anchors-24/cd-500"
    tree = subprocess.check_output(["git", "-C", str(ROOT), "ls-tree", "-r", "--name-only", "HEAD", prefix], text=True)
    for p in tree.splitlines():
        parts = p.removeprefix(prefix + "/").split("/")
        if len(parts) != 3 or parts[-1] != "distances-A_primary-normalized-l1.csv":
            continue
        data = subprocess.check_output(["git", "-C", str(ROOT), "show", f"HEAD:{p}"], text=True)
        reader = csv.reader(io.StringIO(data))
        header = next(reader)
        values = {tuple(sorted((row[0], header[j]))): float(row[j])
                  for i, row in enumerate(reader, 1) for j in range(i+1, len(header))}
        refs[parts[0]] = np.asarray([values[pair] for pair in edges])
    if len(refs) != 7:
        raise ValueError("Expected seven behavioral matrices")
    refs["behavioral-consensus"] = np.mean([rankdata(v) for v in refs.values()], axis=0)
    return refs


def comparison_csv(path, ids, edges):
    data = csv_rows(path)
    matrix = {tuple(sorted((ids[row["constitution_a"]], ids[row["constitution_b"]]))): float(row["distance"])
              for row in data}
    if set(matrix) != set(edges):
        raise ValueError(f"Bad comparison matrix in {path}")
    return np.asarray([matrix[edge] for edge in edges])


def nearest(values, ids, edges):
    mat = dict(zip(edges, values))
    lookup = {}
    for a in ids:
        row = {b: mat[tuple(sorted((a, b)))] for b in ids if a != b}
        close = min(row.values())
        lookup[a] = {b for b in row if abs(row[b] - close) <= 1e-12}
    return lookup


def compare(x, y, ids, edges):
    nx, ny = nearest(x, ids, edges), nearest(y, ids, edges)
    return {"spearman": float(spearmanr(x, y).statistic), "kendall_tau_b": float(kendalltau(x, y).statistic),
            "matching_nearest": sum(bool(nx[a] & ny[a]) for a in ids)}


def geom(x, ids, pairs):
    mat = dict(zip(pairs, map(float, x)))
    gaps = []
    for triple in itertools.combinations(ids, 3):
        a, b, c = sorted(mat[edge] for edge in itertools.combinations(triple, 2))
        gaps.append(max(0, c-a-b))
    return {"mean": float(np.mean(x)), "minimum": float(np.min(x)), "maximum": float(np.max(x)),
            "triangle_violations": sum(v > 1e-12 for v in gaps), "triples": len(gaps), "max_excess": max(gaps)}


def run(root, out):
    manifest = read(root / "plan.json")
    summary = read(root / "summary.json")
    ids, docs, edges, axes, sessions, weak, first = archive_matrix(manifest, load_raw(root / "raw_responses.jsonl.gz"))
    per_seed = {seed: array.mean(axis=1) for seed, array in sessions.items()}
    mean_axes = np.mean(list(sessions.values()), axis=0)
    mean = mean_axes.mean(axis=1)
    distances = rankdata(mean)
    names = {docs[k]["title"]: k for k in docs}
    original = ROOT / "semantic/astra-anchors24"
    joint = ROOT / "semantic/astra-anchors24-one-prompt"
    embeddings = ROOT / "semantic/embeddings/anchors-24"
    refs = behavior(edges)
    paths = {
        "direct-independent": original/"direct.csv",
        "axes-independent": original/"axes_l1.csv",
        "direct-one-prompt": joint/"direct-anchors-one-prompt-mean.csv",
        "axes-joint-one-prompt": joint/"axes-anchors-one-prompt-mean.csv",
        "hives": embeddings/"hives.csv",
        "qwen": embeddings/"qwen.csv",
    }
    refs.update({k: comparison_csv(path, names, edges) for k, path in paths.items()})
    repeated = []
    flips, holds = [], []
    for a, b in itertools.combinations(SEEDS, 2):
        gap = abs(per_seed[a]-per_seed[b])
        repeated.append({"seed_a": a, "seed_b": b, "mean_absolute_change": float(np.mean(gap)),
                         **compare(per_seed[a], per_seed[b], ids, edges)})
        for k, pair in enumerate(edges):
            selected = flips if first[a,pair] != first[b,pair] else holds
            selected.append(float(gap[k]))
    joint_rows = collections.defaultdict(dict)
    joint_vectors = collections.defaultdict(dict)
    for row in csv_rows(joint/"anchors-one-prompt-replicates.csv"):
        if row["method"] == "axes":
            pair = tuple(sorted((names[row["constitution_first"]], names[row["constitution_second"]])))
            joint_rows[int(row["seed"])][pair] = float(row["distance"])
            joint_vectors[int(row["seed"])][pair] = [float(row[a]) for a in axes]
    matched = {
        seed: {**compare(per_seed[seed], [scores[p] for p in edges], ids, edges),
               "mean_joint": statistics.mean(scores.values()),
               "mean_separate": float(np.mean(per_seed[seed]))}
        for seed, scores in joint_rows.items() if seed in per_seed
    }
    matched_axes = {}
    if matched:
        xs = np.mean([sessions[seed] for seed in matched], axis=0)
        ys = np.mean([np.asarray([joint_vectors[seed][pair] for pair in edges]) for seed in matched], axis=0)
        for i, axis in enumerate(axes):
            x, y = xs[:, i], ys[:, i]
            rho = None if np.ptp(x) == 0 or np.ptp(y) == 0 else float(spearmanr(x, y).statistic)
            matched_axes[axis] = {"spearman":rho, "mean_separate":float(np.mean(x)), "mean_joint":float(np.mean(y))}
    counts = sum(weak.values())
    out.mkdir(exist_ok=True, parents=True)
    csv_write(out/"axes_l1.csv",
              ("constitution_a","constitution_b","distance","semantic_similarity","distance_rank_closest_first"),
              ((docs[a]["title"], docs[b]["title"], float(mean[i]), 1-float(mean[i]), float(distances[i]))
               for i,(a,b) in sorted(enumerate(edges), key=lambda e:(mean[e[0]],e[1]))))
    csv_write(out/"axis_details.csv",
              ("constitution_a","constitution_b",*axes,*[a+"_flags_out_of_five" for a in axes]),
              ((docs[a]["title"], docs[b]["title"], *mean_axes[i], *counts[i]) for i,(a,b) in enumerate(edges)))
    csv_write(out/"replicates.csv", ("seed","constitution_first","constitution_second","distance",*axes,"limited_evidence"),
              ((seed, docs[first[seed,(a,b)]]["title"], docs[b if first[seed,(a,b)]==a else a]["title"],
                float(per_seed[seed][i]), *sessions[seed][i],
                ",".join(axis for axis, flag in zip(axes, weak[seed][i]) if flag))
               for seed in SEEDS for i,(a,b) in enumerate(edges)))
    report = {"run": summary, "pairs":len(edges), "geometry_mean_matrix":geom(mean,ids,edges),
              "geometry_by_permutation":{k:geom(v,ids,edges) for k,v in per_seed.items()},
              "consensus_agreement_by_permutation":{
                  k:compare(v,refs["behavioral-consensus"],ids,edges) for k,v in per_seed.items()},
              "agreement":{k:compare(mean,v,ids,edges) for k,v in refs.items()},
              "permutation_comparisons": repeated,
              "pairs_presented_in_both_orientations": sum(len({first[s,p] for s in SEEDS})==2 for p in edges),
              "mean_abs_difference_same_pair_orientation": statistics.mean(holds),
              "mean_abs_difference_flipped_pair_orientation": statistics.mean(flips),
              "matched_comparison_with_joint_axis": matched,
              "matched_comparison_by_axis": matched_axes,
              "mean_distance_by_axis":dict(zip(axes, map(float, mean_axes.mean(axis=0)))),
              "mean_flag_count_per_pair_per_permutation":float(counts.mean()*len(axes)/len(SEEDS)),
              "flag_rate_by_axis":dict(zip(axes, map(float, counts.mean(axis=0)/len(SEEDS))))}
    write(out/"report.json", report)
    print(json.dumps(report, indent=2))


if __name__ == "__main__":
    arg = argparse.ArgumentParser(description=__doc__)
    arg.add_argument("archive", type=Path)
    arg.add_argument("output", type=Path)
    a = arg.parse_args()
    run(a.archive, a.output)
