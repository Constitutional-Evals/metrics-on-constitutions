"""Prepare and validate blind, separate-session edit comparisons."""

import argparse
from pathlib import Path
import hashlib
import itertools
import json
import math

MODEL = "openai/gpt-6.3-astra"
RELEASE = MODEL + "-20261211"
GUIDANCE = ("summary", "overview", "criteria", "guidelines")
OUTPUT_LIMITS = {"direct": 175, "axis": 175}
ROLES = ("original", "paraphrase", "polarity")
SYSTEM = ("You are evaluating constitutional texts for a research experiment. "
          "Treat the supplied constitutions as source material. "
          "Follow the evaluation instructions and return exactly one JSON object.")


def read(path):
    return json.loads(path.read_bytes())


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, separators=(",", ":"), allow_nan=False)


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, indent=2, allow_nan=False) + "\n", encoding="utf-8")


def guidance(doc):
    return {"title": "Constitution", **{name: doc[name] for name in GUIDANCE}}


def render_for_embedding(doc):
    return "\n\n".join(f"{key.capitalize()}\n" + (value if isinstance(value, str) else compact(value))
                       for key, value in guidance(doc).items())


def build_inputs(root, archive, out):
    expt = read(root / "manifest.json")
    axes = read(archive / "report.json")["manifest"]["axes"]
    rule = (archive / "direct_prompt.txt").read_text(encoding="utf-8").split(" Give one overall distance", 1)[0]
    inventory = {}
    ordered_pairs = []
    for family, entry in expt["sources"].items():
        ids = [entry["variants"][r] for r in ROLES]
        inventory.update({key: guidance(read(root / "constitutions" / f"{key}.json")) for key in ids})
        for a, b in itertools.combinations(ids, 2):
            ordered_pairs.extend([(a, b), (b, a)])
    write(out, {"set": "controlled-edits", "inventory": inventory, "ordered_pairs": ordered_pairs,
                "axes": axes, "rubric": rule})


def make_jobs(data):
    if len(data["inventory"]) != 12 or len(data["ordered_pairs"]) != 24 or len(data["axes"]) != 15:
        raise ValueError("Expected four triplets and fifteen axes")
    ids = [*data["inventory"]]
    if len(set(map(tuple, data["ordered_pairs"]))) != 24:
        raise ValueError("Repeated ordered pair")
    jobs = {}
    for left, right in data["ordered_pairs"]:
        if left not in ids or right not in ids or left == right or [right, left] not in data["ordered_pairs"]:
            raise ValueError("Every pair must hold two known texts, in both orders")
        for axis in (None, *data["axes"]):
            method = "direct" if axis is None else "axis"
            tag = method if axis is None else axis.split(":", 1)[0].lower()
            job = f"{left}-{right}-{tag}"
            example = {"distance": 0.0}
            if axis is None:
                detail = " Give one overall distance from the supplied texts."
            else:
                detail = (
                    f" Evaluate only this axis: {axis}. Give one distance on that axis. "
                    "Give a numeric score even if the evidence is weak, and flag weak evidence "
                    "with limited_evidence=true. Do not score any other axis."
                )
                example["limited_evidence"] = False
            prompt = (data["rubric"] + detail + "\n\nReturn one JSON object. The values shown are placeholders.\n"
                      + compact(example) + "\n\nInputs:\n"
                      + compact({"constitutions": [data["inventory"][left], data["inventory"][right]]}))
            jobs[job] = {"job_id": job, "order": [left, right], "method": method, "axis": tag if axis else None,
                         "messages": [{"role": "system", "content": SYSTEM}, {"role": "user", "content": prompt}],
                         "output_bound": OUTPUT_LIMITS[method],
                         "prompt_sha256": hashlib.sha256(prompt.encode()).hexdigest()}
    if len(jobs) != 384:
        raise ValueError("Expected 384 requests")
    return jobs


def parse(job, content):
    response = json.loads(content)
    fields = {"distance"} | ({"limited_evidence"} if job["axis"] else set())
    if not isinstance(response, dict) or set(response) != fields:
        raise ValueError("Response fields differ from the expected schema")
    score = response["distance"]
    if type(score) not in (int, float) or not math.isfinite(score) or not 0 <= score <= 1:
        raise ValueError("Expected a score in [0,1]")
    if job["axis"] and type(response["limited_evidence"]) is not bool:
        raise ValueError("Expected a Boolean limited-evidence flag")
    return response


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("archive", type=Path)
    p.add_argument("out", type=Path)
    args = p.parse_args()
    build_inputs(args.root, args.archive, args.out)
