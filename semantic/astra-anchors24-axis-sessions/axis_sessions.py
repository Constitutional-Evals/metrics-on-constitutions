"""Render and check the isolate-one-axis, all-anchor prompts."""

import argparse
import hashlib
import itertools
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
ORIGINAL = ROOT / "semantic/astra-anchors24"
MODEL = "openai/gpt-6.3-astra"
RELEASE = MODEL + "-20261211"
SEEDS = tuple(range(2026121801, 2026121806))
DIGEST = "9936a38d973cf06e39832cf04768558228ddac6b6f53dfee8d408ab02321876c"
OUTPUT_BOUND = 6000


def read(path):
    return json.loads(Path(path).read_bytes())


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def write(path, obj):
    Path(path).write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def source():
    config = read(ROOT / "configs/constitution-sets.json")["sets"]["anchors-24"]
    docs = {key: read(ROOT / config["directory"] / f"{key}.json") for key in config["order"]}
    report = read(ORIGINAL / "report.json")["manifest"]
    digest = hashlib.sha256(json.dumps(docs, sort_keys=True, ensure_ascii=False).encode()).hexdigest()
    if digest != DIGEST or {k: v["title"] for k, v in docs.items()} != report["titles"]:
        raise ValueError("Anchor inputs differ from the previous Astra study")
    axes = report["axes"]
    if len(docs) != 24 or [row.split(":", 1)[0] for row in axes] != [f"A{i:02d}" for i in range(1, 16)]:
        raise ValueError("Expected 24 anchor texts and 15 ordered axes")
    return docs, axes


def prepare():
    docs, axes = source()
    rubric = (ORIGINAL / "direct_prompt.txt").read_text(encoding="utf-8").split(" Give one overall distance", 1)[0]
    system = (ORIGINAL / "system_prompt.txt").read_text(encoding="utf-8")
    jobs = {}
    for seed in SEEDS:
        # Same inventory orders as the five one-prompt direct runs.
        order = random.Random(f"anchors-24-{seed}").sample(sorted(docs), len(docs))
        inputs = compact({"constitutions": [{"index": i, "constitution": docs[k]}
                                            for i, k in enumerate(order, 1)]})
        for axis in axes:
            key = axis.split(":", 1)[0]
            user = (rubric + "\n\nConstitution index and texts:\n" + inputs
                    + f"\n\nScore exactly one axis: {axis}. Evaluate every unordered pair once in upper "
                      "triangular order, using index i first and index j second. For each pair give a "
                      "numeric distance even when the evidence is weak, and set limited_evidence=true "
                      "if the evidence is weak. Return exactly one JSON object with key \"rows\"; its value "
                      "must contain 276 rows [i,j,distance,limited_evidence], with Boolean flags. "
                      "Include all pairs from [1,2] through [23,24].")
            messages = [{"role": "system", "content": system}, {"role": "user", "content": user}]
            job_id = f"anchors24-{seed}-{key.lower()}"
            jobs[job_id] = {"job_id": job_id, "seed": seed, "axis": key, "axis_label": axis,
                            "order": order, "messages": messages, "output_bound": OUTPUT_BOUND,
                            "prompt_sha256": hashlib.sha256(compact(messages).encode()).hexdigest()}
    if len(jobs) != 75:
        raise ValueError("Expected 75 separate axis sessions")
    return jobs


def parse(content):
    data = json.loads(content)
    if not isinstance(data, dict) or set(data) != {"rows"} or not isinstance(data["rows"], list):
        raise ValueError("Expected one object with a list of rows")
    expected = set(itertools.combinations(range(1, 25), 2))
    rows = {}
    for row in data["rows"]:
        if not isinstance(row, list) or len(row) != 4:
            raise ValueError("Expected four entries for every pair")
        i, j, value, flag = row
        if type(i) is not int or type(j) is not int or (i, j) not in expected or (i, j) in rows:
            raise ValueError("Unexpected or duplicate index pair")
        if type(value) not in (int, float) or not math.isfinite(value) or not 0 <= value <= 1:
            raise ValueError("Expected a distance in [0,1]")
        if type(flag) is not bool:
            raise ValueError("Expected a Boolean weak-evidence flag")
        rows[i, j] = [i, j, value, flag]
    if rows.keys() != expected:
        raise ValueError(f"Expected 276 indexed pairs, got {len(rows)}")
    return [rows[i] for i in sorted(rows)]


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    write(args.out, {k: v for k, v in prepare().items()})
