"""Score the two text-only Astra methods after validating all 1,200 judgments."""

import argparse
import csv
import hashlib
import itertools
import statistics
from collections import Counter, defaultdict
from pathlib import Path

from experiment import (
    ROOT, compare, load_sources, ranks, reference_matrices, triangle_audit, validate, write_json,
)


def table(path, fieldnames, rows):
    with path.open("w", encoding="utf-8", newline="") as stream:
        writer = csv.writer(stream)
        writer.writerow(fieldnames)
        writer.writerows(rows)


def describe(values):
    return {"mean": statistics.mean(values), "median": statistics.median(values),
            "max": max(values)}


def scoring(run, responses, out):
    manifest, jobs, accepted = validate(run, responses, require_complete=True)
    if manifest["scope"] != "text-only":
        raise ValueError("This scorer expects text-only judgments")
    cs, _, _, axes, files = load_sources()
    hashes = {str(p.relative_to(ROOT)): hashlib.sha256(p.read_bytes()).hexdigest() for p in files}
    if hashes != manifest["source_sha256"]:
        raise ValueError("The pinned data changed")
    axis_ids = [a.split(":", 1)[0] for a in axes]
    directions = defaultdict(dict)
    for job_id, job in jobs.items():
        order = tuple(job["order"])
        pair = tuple(sorted(job["pair"]))
        key = pair, job["method"]
        if order in directions[key]:
            raise ValueError("Duplicate orientation")
        directions[key][order] = accepted[job_id]
    all_pairs = list(itertools.combinations(sorted(cs), 2))
    matrices = {k: {} for k in ("direct", "axes_l1")}
    original = {k: {} for k in matrices}
    reversed_ = {k: {} for k in matrices}
    axis_rows = []
    axis_differences = defaultdict(list)
    axis_distances = defaultdict(list)
    axis_flags = Counter()
    for pair in all_pairs:
        forward, backward = pair, pair[::-1]
        direct = directions[pair, "direct"]
        indirect = directions[pair, "axes"]
        left, left_flags = indirect[forward]
        right, right_flags = indirect[backward]
        expected = [direct[forward], direct[backward], left, right]
        if len(direct) != 2 or len(indirect) != 2 or not all(x is not None for x in expected):
            raise ValueError("Expected each pair in both orientations")
        original["direct"][pair] = direct[forward]
        reversed_["direct"][pair] = direct[backward]
        original["axes_l1"][pair] = statistics.mean(left.values())
        reversed_["axes_l1"][pair] = statistics.mean(right.values())
        averaged = {a: (left[a] + right[a]) / 2 for a in axis_ids}
        matrices["direct"][pair] = statistics.mean((direct[forward], direct[backward]))
        matrices["axes_l1"][pair] = statistics.mean(averaged.values())
        axis_rows.append([cs[pair[0]]["title"], cs[pair[1]]["title"],
                          *[averaged[a] for a in axis_ids],
                          *[left[a] for a in axis_ids], *[right[a] for a in axis_ids],
                          ",".join(sorted(left_flags)), ",".join(sorted(right_flags))])
        axis_flags.update(set(left_flags) | set(right_flags))
        for a in axis_ids:
            axis_differences[a].append(abs(left[a] - right[a]))
            axis_distances[a].append(averaged[a])

    out.mkdir(parents=True)
    for method, matrix in matrices.items():
        order = ranks(matrix)
        table(out / f"{method}.csv",
              ["constitution_a", "constitution_b", "distance", "semantic_similarity",
               "distance_rank_closest_first", "distance_a_first", "distance_b_first"],
              ([cs[a]["title"], cs[b]["title"], d, 1 - d, order[a, b],
                original[method][a, b], reversed_[method][a, b]]
               for (a, b), d in sorted(matrix.items(), key=lambda row: (row[1], row[0]))))
    table(out / "axis_details.csv",
          ["constitution_a", "constitution_b", *axis_ids, *[a + "_a_first" for a in axis_ids],
           *[a + "_b_first" for a in axis_ids], "limited_evidence_a_first", "limited_evidence_b_first"],
          axis_rows)
    model_ranks = {key: ranks(value) for key, value in reference_matrices().items()}
    model_ranks["seven_model_consensus"] = ranks({
        pair: statistics.mean(m[pair] for m in model_ranks.values()) for pair in all_pairs
    })
    write_json(out / "report.json", {
        "manifest": manifest, "pair_count": len(all_pairs), "valid_judgments": len(accepted),
        "responses_sha256": hashlib.sha256(responses.read_bytes()).hexdigest(),
        "spearman_vs_behavioral": {k: compare(d, model_ranks) for k, d in matrices.items()},
        "spearman_between_astra_methods": compare(matrices["direct"], {"axes_l1": ranks(matrices["axes_l1"])})["axes_l1"],
        "triangle_inequality": {k: triangle_audit(d, cs) for k, d in matrices.items()},
        "method_distance_summary": {k: describe(list(d.values())) for k, d in matrices.items()},
        "order_effect": {k: {
            "absolute_distance_change": describe([abs(original[k][p] - reversed_[k][p]) for p in all_pairs]),
            "spearman_between_orders": compare(original[k], {"reversed": ranks(reversed_[k])})["reversed"],
        } for k in matrices},
        "axes": {axis: {
            "label": label,
            "distance": describe(axis_distances[axis]),
            "absolute_distance_change_between_orders": describe(axis_differences[axis]),
            "pairs_with_limited_evidence_flag_in_either_order": axis_flags[axis],
        } for axis, label in (a.split(": ", 1) for a in axes)},
    })


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("run", type=Path)
    parser.add_argument("responses", type=Path)
    parser.add_argument("out", type=Path)
    args = parser.parse_args()
    scoring(args.run, args.responses, args.out)
