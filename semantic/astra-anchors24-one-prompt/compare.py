"""Compare archived Astra judgments and local embeddings on the frozen sets."""

import argparse
import csv
import io
import itertools
import statistics
import subprocess
from pathlib import Path

import numpy as np
from scipy.stats import kendalltau, rankdata, spearmanr

from design import ROOT, SEMANTIC, SETS, inputs, parse_response, read, write


def checked_csv(path, name_to_id):
    with path.open(encoding="utf-8", newline="") as stream:
        matrix = {}
        for r in csv.DictReader(stream):
            pair = tuple(sorted((name_to_id[r["constitution_a"]], name_to_id[r["constitution_b"]])))
            if pair in matrix:
                raise ValueError(f"Duplicate pair in {path.name}")
            matrix[pair] = float(r["distance"])
    return matrix


def git(*args):
    return subprocess.check_output(["git", "-C", str(ROOT), *args]).decode()


def behavioral(dataset):
    scope = f"results/{dataset}/cd-500"
    paths = git("ls-tree", "-r", "--name-only", "HEAD", "--", scope).splitlines()
    values = {}
    for path in paths:
        elements = path.removeprefix(scope + "/").split("/")
        if len(elements) != 3 or elements[2] != "distances-A_primary-normalized-l1.csv":
            continue
        reader = csv.reader(io.StringIO(git("show", f"HEAD:{path}")))
        header = next(reader)
        matrix = {}
        for i, row in enumerate(reader, 1):
            for j in range(i + 1, len(header)):
                matrix[tuple(sorted((row[0], header[j])))] = float(row[j])
        values[elements[0]] = matrix
    if len(values) != 7:
        raise ValueError("Expected seven cd-500 model matrices")
    return values


def distances(dataset, embedding_dir):
    docs, _ = inputs(dataset)
    names = {doc["title"]: key for key, doc in docs.items()}
    source = SEMANTIC / SETS[dataset]
    paths = {"direct-independent": source / "direct.csv", "axes-independent": source / "axes_l1.csv"}
    paths.update({k: embedding_dir / dataset / f"{k}.csv" for k in ("hives", "qwen")})
    return {label: checked_csv(path, names) for label, path in paths.items()}


def geometry(matrix, keys):
    excess = []
    for triple in itertools.combinations(keys, 3):
        a, b, c = sorted(matrix[k] for k in itertools.combinations(triple, 2))
        excess.append(max(0, c - a - b))
    return {"mean": statistics.mean(matrix.values()), "minimum": min(matrix.values()),
            "maximum": max(matrix.values()), "triangle_violations": sum(x > 1e-12 for x in excess),
            "triples": len(excess), "max_excess": max(excess)}


def summarize_run(run_dir, out, keys, titles):
    plans = read(run_dir / "plans.json")
    responses = read(run_dir / "accepted.json")
    summary = read(run_dir / "summary.json")
    if set(responses) - set(plans) or summary["accepted"] != len(responses):
        raise ValueError("Accepted responses do not match the run report")
    rows = {job: parse_response(plans[job]["plan"], response["raw"]) for job, response in responses.items()}
    if any(
        [dict(x, order=list(x["order"])) for x in parsed] != responses[job]["parsed"]
        for job, parsed in rows.items()
    ):
        raise ValueError("Replayed raw messages disagree with validated outputs")
    order_coverage = {}
    by_method = {}
    job_matrices = {}
    edges = list(itertools.combinations(keys, 2))
    for job, parsed in rows.items():
        plan = plans[job]["plan"]
        job_matrix = {tuple(sorted(row["order"])): row["distance"] for row in parsed}
        if set(job_matrix) != set(edges):
            raise ValueError("Missing pair")
        job_matrices[job] = job_matrix
        order_coverage[job] = {tuple(sorted(row["order"])): row["order"][0] for row in parsed}
        by_method.setdefault(plan["method"], []).append(job)
    all_methods = {}
    with (out / "anchors-one-prompt-replicates.csv").open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(("method", "seed", "constitution_first", "constitution_second", "distance",
                         *[f"A{i:02}" for i in range(1, 16)], "limited_evidence"))
        for job, parsed in rows.items():
            plan = plans[job]["plan"]
            for row in parsed:
                a, b = row["order"]
                writer.writerow((plan["method"], plan["seed"], titles[a], titles[b], row["distance"],
                                 *row.get("axis_distances", [""] * 15),
                                 ",".join(f"A{i:02}" for i in row.get("limited_evidence", []))))
    for method, jobs in sorted(by_method.items()):
        matrix = np.array([[job_matrices[j][e] for e in edges] for j in jobs])
        mean_matrix = dict(zip(edges, matrix.mean(axis=0).tolist()))
        correlations, changes, flipped, same = [], [], [], []
        for i, j in itertools.combinations(range(len(jobs)), 2):
            correlations.append(float(spearmanr(matrix[i], matrix[j]).statistic))
            gap = abs(matrix[i] - matrix[j])
            changes.append(float(gap.mean()))
            for k, e in enumerate(edges):
                if order_coverage[jobs[i]][e] != order_coverage[jobs[j]][e]:
                    flipped.append(gap[k])
                else:
                    same.append(gap[k])
        all_methods[method] = {"valid_permutations": len(jobs), "geometry_by_job": {
            j: geometry(job_matrices[j], keys) for j in jobs},
            "rank_correlation_between_permutations": correlations,
            "mean_absolute_difference_between_permutations": statistics.mean(changes) if changes else None,
            "mean_absolute_difference_same_orientation": float(np.mean(same)) if same else None,
            "mean_absolute_difference_flipped_orientation": float(np.mean(flipped)) if flipped else None,
            "pairs_seen_in_both_orientations": sum(len({order_coverage[j][edge] for j in jobs}) == 2 for edge in edges),
            "mean_matrix": geometry(mean_matrix, keys)}
        if method == "axes":
            all_methods[method]["mean_flagged_axes_by_job"] = {
                j: statistics.mean(len(row["limited_evidence"]) for row in rows[j]) for j in jobs}
        job_matrices[f"{method}-one-prompt"] = mean_matrix
        with (out / f"{method}-anchors-one-prompt-mean.csv").open("w", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("constitution_a", "constitution_b", "distance", "permutations"))
            for (a, b), distance in sorted(mean_matrix.items(), key=lambda x: (x[1], x[0])):
                writer.writerow((titles[a], titles[b], distance, len(jobs)))
    return {k: job_matrices[k] for k in job_matrices if k.endswith("-one-prompt")}, {"methods": all_methods, "batch": summary}


def compare(dataset, embed_dir, out, run_dir):
    docs, _ = inputs(dataset)
    keys = sorted(docs)
    titles = {k: docs[k]["title"] for k in keys}
    edges = list(itertools.combinations(keys, 2))
    matrices = distances(dataset, embed_dir)
    astra = {}
    if dataset == "anchors-24" and run_dir is not None:
        added, astra = summarize_run(run_dir, out, keys, titles)
        matrices.update(added)
    references = behavioral(dataset)
    consensus_ranks = np.mean([rankdata([d[p] for p in edges]) for d in references.values()], axis=0)
    matrices["behavioral-consensus"] = dict(zip(edges, consensus_ranks.tolist()))
    vector = {k: [d[p] for p in edges] for k, d in (matrices | references).items()}
    values = {}
    nearest = {}
    for name, m in matrices.items():
        nn = {}
        for a in keys:
            row = {b: m[tuple(sorted((a,b)))] for b in keys if a != b}
            best = min(row.values())
            nn[a] = {b for b in row if abs(row[b] - best) < 1e-12}
        nearest[name] = nn
    for a, b in itertools.combinations(matrices, 2):
        values[f"{a} / {b}"] = {
            "spearman": float(spearmanr(vector[a], vector[b]).statistic),
            "kendall_tau_b": float(kendalltau(vector[a], vector[b]).statistic),
            "matching_nearest": sum(bool(nearest[a][k] & nearest[b][k]) for k in keys),
        }
    details = {name: {"geometry": geometry(m, keys),
                      "nearest_pairs": [(titles[a], titles[b], distance)
                                        for (a,b), distance in sorted(m.items(), key=lambda x:(x[1],x[0]))[:4]],
                      "farthest_pairs": [(titles[a], titles[b], distance)
                                         for (a,b), distance in sorted(m.items(), key=lambda x:(-x[1],x[0]))[:4]],
                      "spearman_vs_each_behavioral_model": {
                          model: float(spearmanr(vector[name], vector[model]).statistic) for model in references},
                      "independent_order_gap": None}
               for name, m in matrices.items() if name != "behavioral-consensus"}
    for name, filename in (("direct-independent","direct.csv"), ("axes-independent","axes_l1.csv")):
        with (SEMANTIC/SETS[dataset]/filename).open() as stream:
            details[name]["independent_order_gap"] = statistics.mean(
                abs(float(r["distance_a_first"])-float(r["distance_b_first"])) for r in csv.DictReader(stream))
    return {"constitution_count": len(keys), "pair_count": len(edges), "agreement": values,
            "methods": details, "one_prompt": astra}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("embeddings", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("--astra", type=Path)
    args = parser.parse_args()
    args.out.mkdir(parents=True, exist_ok=True)
    for dataset in SETS:
        write(args.out / f"{dataset}-comparisons.json", compare(dataset, args.embeddings, args.out, args.astra))
