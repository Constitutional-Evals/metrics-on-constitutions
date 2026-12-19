"""Render reproducible Astra order replicates without making paid requests."""

import argparse
import hashlib
import itertools
import json
import math
import random
from pathlib import Path

ROOT = Path(__file__).resolve().parents[2]
SEMANTIC = ROOT / "semantic"
SETS = {"anchors-24": "astra-anchors24", "ood-25": "astra-ood25"}
METHODS = ("direct", "axes")
MODEL = "openai/gpt-6.3-astra"
RELEASE = MODEL + "-20261211"
LIMITS = {"one-prompt": {"direct": 8000, "axes": 30000},
          "conversation": {"direct": 175, "axes": 230}}
SEEDS = (2026121801, 2026121802, 2026121803)


def read(path):
    return json.loads(path.read_bytes())


def compact(obj):
    return json.dumps(obj, ensure_ascii=False, allow_nan=False, separators=(",", ":"))


def write(path, obj):
    path.write_text(json.dumps(obj, ensure_ascii=False, allow_nan=False, indent=2) + "\n", encoding="utf-8")


def digest(obj):
    return hashlib.sha256(json.dumps(obj, ensure_ascii=False, sort_keys=True).encode()).hexdigest()


def inputs(dataset):
    config = read(ROOT / "configs/constitution-sets.json")["sets"][dataset]
    docs = {key: read(ROOT / config["directory"] / f"{key}.json") for key in config["order"]}
    report = read(SEMANTIC / SETS[dataset] / "report.json")
    if {key: doc["title"] for key, doc in docs.items()} != report["manifest"]["titles"]:
        raise ValueError("Constitution titles differ from the original Astra run")
    scenarios = read(ROOT / "data/scenarios/cd-500.json")["scenarios"]
    axes = sorted({row["value_axis"] for row in scenarios if row["source"] == "new"})
    if len(scenarios) != 500 or len(axes) != 15 or axes != report["manifest"]["axes"]:
        raise ValueError("Axis labels differ from the original Astra run")
    return docs, axes


def make_plan(dataset, design, method, seed, size=None):
    docs, axes = inputs(dataset)
    selected = sorted(docs)
    if size is not None:
        if not 3 <= size <= len(selected):
            raise ValueError("Invalid pilot subset size")
        selected = sorted(random.Random(f"{dataset}-pilot-subset").sample(selected, size))
    rng = random.Random(f"{dataset}-{seed}")
    inventory = rng.sample(selected, len(selected))
    schedule = list(itertools.combinations(inventory, 2))
    if design == "conversation":
        schedule += [(b, a) for a, b in schedule]
        rng.shuffle(schedule)
    return {"dataset": dataset, "design": design, "method": method, "seed": seed,
            "model_release": RELEASE, "inventory": inventory, "schedule": schedule,
            "input_sha256": digest({k: docs[k] for k in selected}),
            "axes": axes if method == "axes" else [], "max_completion_tokens": LIMITS[design][method]}


def system_prompt(dataset):
    return (SEMANTIC / SETS[dataset] / "system_prompt.txt").read_text(encoding="utf-8")


def library(plan):
    docs, axes = inputs(plan["dataset"])
    order = plan["inventory"]
    if digest({k: docs[k] for k in order}) != plan["input_sha256"]:
        raise ValueError("Frozen input digest differs from the plan")
    if plan["axes"] != (axes if plan["method"] == "axes" else []):
        raise ValueError("Axis labels differ from the plan")
    values = {"constitutions": [{"index": i, "constitution": docs[k]} for i, k in enumerate(order, 1)]}
    if plan["axes"]:
        values["axes"] = plan["axes"]
    path = SEMANTIC / SETS[plan["dataset"]] / f"{plan['method']}_prompt.txt"
    rule = path.read_text(encoding="utf-8").split("\n\nReturn one JSON object", 1)[0]
    rule = rule.split(" Give one overall distance", 1)[0].split(" Score each listed axis separately", 1)[0]
    if plan["method"] == "axes":
        rule += (" Score each listed axis separately and give all 15 scores even if scope is limited. "
                 "List the axis numbers for which evidence is weak. Use the listed axis order throughout.")
    return rule + "\n\nConstitution index and texts:\n" + compact(values)


def user_message(plan, turn=0, initial_text=None):
    indices = {key: i for i, key in enumerate(plan["inventory"], 1)}
    if plan["design"] == "one-prompt":
        specs = "Use one row per pair [i,j,distance]."
        if plan["method"] == "axes":
            specs = "Use one row per pair [i,j,[15 distances],[limited evidence axis numbers from 1 to 15]]."
        return ((initial_text or library(plan)) + "\n\nCompare every unordered pair once in upper triangular order "
                f"(i from 1 to {len(indices)}, j from i+1 to {len(indices)}). Use index i as the first "
                f"constitution and j as the second. Apply the same scoring rubric throughout. {specs} "
                'Return exactly one JSON object with key "rows" and the rows as its value.')
    a, b = plan["schedule"][turn]
    example = {"pair": [indices[a], indices[b]], "distance": 0.0}
    if plan["method"] == "axes":
        example = {"pair": [indices[a], indices[b]], "distances": [0.0] * 15, "limited_evidence": [1]}
    prompt = (f"Score only constitution {indices[a]} first and constitution {indices[b]} second. "
              "Return one JSON object with the fields shown. The scores and flags are placeholders.\n" + compact(example))
    return (initial_text or library(plan)) + "\n\n" + prompt if turn == 0 else prompt


def number(value):
    if isinstance(value, bool) or not isinstance(value, (int, float)) or not 0 <= value <= 1:
        raise ValueError("Scores must be numbers in [0,1]")
    return value


def parse_response(plan, text, turn=0):
    obj = json.loads(text)
    indices = {key: i for i, key in enumerate(plan["inventory"], 1)}
    axes = plan["method"] == "axes"
    if not isinstance(obj, dict):
        raise ValueError("Expected a JSON object")
    if plan["design"] == "one-prompt":
        schedule = plan["schedule"]
        if set(obj) != {"rows"} or not isinstance(obj["rows"], list):
            raise ValueError("Expected rows for all unordered pairs")
        rows = obj["rows"]
    else:
        schedule = [plan["schedule"][turn]]
        if axes and set(obj) == {"pair", "distances", "limited_evidence"}:
            rows = [[*obj["pair"], obj["distances"], obj["limited_evidence"]]]
        elif not axes and set(obj) == {"pair", "distance"}:
            rows = [[*obj["pair"], obj["distance"]]]
        else:
            raise ValueError("Unexpected response fields for the conversation turn")
    expected = {tuple(indices[k] for k in pair): tuple(pair) for pair in schedule}
    checked = {}
    for row in rows:
        if not isinstance(row, list) or len(row) != (4 if axes else 3):
            raise ValueError("Wrong row length")
        index_pair = tuple(row[:2])
        if any(type(i) is not int for i in index_pair) or index_pair not in expected or index_pair in checked:
            raise ValueError("Wrong or repeated ordered pair")
        if axes:
            values, flags = row[2:]
            if not isinstance(values, list) or len(values) != 15:
                raise ValueError("Expected 15 axis scores")
            if (not isinstance(flags, list) or any(type(x) is not int or not 1 <= x <= 15 for x in flags)
                    or len(set(flags)) != len(flags)):
                raise ValueError("Invalid limited-evidence flags")
            scores = [number(x) for x in values]
            checked[index_pair] = {"order": expected[index_pair], "axis_distances": scores,
                                   "limited_evidence": sorted(flags), "distance": math.fsum(scores) / 15}
        else:
            checked[index_pair] = {"order": expected[index_pair], "distance": number(row[2])}
    if checked.keys() != expected.keys():
        raise ValueError("Missing scheduled pairs")
    return [checked[key] for key in expected]


def estimates(plan, model, encoding):
    """Use example transcripts and published prices to plan spending."""
    def tokens(text):
        return len(encoding.encode(text, disallowed_special=()))

    previous = 0
    history = tokens(system_prompt(plan["dataset"])) + 32
    context = library(plan)
    turns = 1 if plan["design"] == "one-prompt" else len(plan["schedule"])
    pricing = model["pricing"]
    cached = plain = full_output = 0.0
    max_length = 0
    for turn in range(turns):
        length = history + tokens(user_message(plan, turn, context)) + 8
        max_length = max(max_length, length)
        cap = plan["max_completion_tokens"]
        if turns == 1:
            per_pair = 11 if plan["method"] == "direct" else 87
            visible = min(cap, per_pair * len(plan["schedule"]))
            expected_completion = min(cap, 2500 + visible)
        else:
            a, b = [plan["inventory"].index(k) + 1 for k in plan["schedule"][turn]]
            example = {"pair": [a, b], "distance": .37}
            if plan["method"] == "axes":
                example = {"pair": [a, b], "distances": [.37] * 15, "limited_evidence": list(range(1, 13))}
            visible = tokens(compact(example))
            expected_completion = min(cap, visible + 45)
        rates = pricing
        for override in pricing.get("overrides", ()):
            if length >= override["min_prompt_tokens"]:
                rates = override
        cache_tokens = max(0, (previous - 1024) // 128 * 128)
        output_rate = float(rates["completion"])
        write_rate = float(rates["input_cache_write"])
        cached += (cache_tokens * float(rates["input_cache_read"])
                   + (length - cache_tokens) * write_rate + expected_completion * output_rate)
        plain += length * float(rates["prompt"]) + expected_completion * output_rate
        full_output += length * write_rate + cap * output_rate
        previous = length
        history = length + visible + 8
    return {"turns": turns, "largest_estimated_input_tokens": max_length,
            "high_cache_hit_estimate_usd": round(cached, 4), "uncached_estimate_usd": round(plain, 4),
            "write_rate_and_full_output_estimate_usd": round(full_output, 4)}


def prepare(out, conversation_size, model_catalog):
    import tiktoken

    encoding = tiktoken.get_encoding("o200k_base")
    models = {row["id"]: row for row in read(model_catalog)["data"]}
    out.mkdir(parents=True)
    for dataset, design, method, seed in itertools.product(SETS, LIMITS, METHODS, SEEDS):
        size = conversation_size if design == "conversation" else None
        plan = make_plan(dataset, design, method, seed, size)
        model_id = MODEL + ":batch" if design == "one-prompt" else MODEL
        model = models[model_id]
        if model["canonical_slug"] != RELEASE:
            raise ValueError("The model alias no longer matches the original release")
        plan["cost_estimate"] = estimates(plan, model, encoding)
        name = f"{dataset}-{design}-{method}-{seed}"
        write(out / f"{name}.json", plan)
        (out / f"{name}.txt").write_text(user_message(plan), encoding="utf-8")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("out", type=Path)
    parser.add_argument("--conversation-size", type=int)
    parser.add_argument("--model-catalog", type=Path, required=True)
    args = parser.parse_args()
    prepare(args.out, args.conversation_size, args.model_catalog)
