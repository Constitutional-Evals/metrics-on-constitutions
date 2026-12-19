"""Evaluate fixed constitution triplets with the two frozen embedding checkpoints."""

import argparse
import csv
import difflib
import itertools
from pathlib import Path

import numpy as np
import torch
from transformers import AutoModel, AutoTokenizer

from pilot import read, render_for_embedding, write

MODELS = {
    "hives": ("snu-aidas/HiVES-2", "fbfc29f57a970668d1a9f9b7e39e3e5889e2e55c"),
    "qwen": ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"),
}


def vectors(model_name, texts, threads):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    model, revision = MODELS[model_name]
    options = {"revision": revision, "local_files_only": True, "trust_remote_code": False, "token": False}
    tokenizer = AutoTokenizer.from_pretrained(model, padding_side="left", **options)
    encoder = AutoModel.from_pretrained(model, use_safetensors=True, dtype=torch.float32, **options).eval()
    lengths = {k: len(tokenizer.encode(text)) for k, text in texts.items()}
    if max(lengths.values()) > encoder.config.max_position_embeddings:
        raise ValueError("Document too long for untruncated encoding")
    ranked = sorted(texts, key=lengths.get)
    result = {}
    for i in range(0, len(ranked), 2):
        keys = ranked[i:i + 2]
        batch = tokenizer([texts[k] for k in keys], padding=True, truncation=False, return_tensors="pt")
        if not torch.all(batch.attention_mask[:, -1]):
            raise ValueError("Last position must be a content token")
        with torch.inference_mode():
            values = encoder(**batch).last_hidden_state[:, -1].cpu().numpy().astype(np.float64)
        norms = np.linalg.norm(values, axis=1)
        if not np.isfinite(norms).all() or np.any(norms == 0):
            raise ValueError("Invalid embedding norms")
        result.update(zip(keys, values / norms[:, None]))
        print(f"{model_name}: encoded {i + len(keys)}/{len(ranked)} documents", flush=True)
    return result, lengths


def distance(u, v):
    return float(np.arccos(np.clip(np.dot(u, v), -1, 1)) / np.pi)


def lexical_distance(a, b):
    match = difflib.SequenceMatcher(a=a.lower().split(), b=b.lower().split(), autojunk=False)
    return 1 - match.ratio()


def run(root, name, threads):
    manifest = read(root / "manifest.json")
    texts = {key: render_for_embedding(read(root / "constitutions" / f"{key}.json"))
             for key in manifest["order"]}
    estimated, lengths = vectors(name, texts, threads)
    output = root / "results"
    output.mkdir(exist_ok=True)
    with (output / f"{name}.csv").open("w", encoding="utf-8", newline="") as f:
        writer = csv.writer(f)
        writer.writerow(("source", "left_role", "right_role", "left_id", "right_id",
                         "angular_distance", "cosine_similarity", "lexical_distance"))
        for family, entry in manifest["sources"].items():
            for (left, a), (right, b) in itertools.combinations(entry["variants"].items(), 2):
                writer.writerow((family, left, right, a, b, distance(estimated[a], estimated[b]),
                                 float(np.dot(estimated[a], estimated[b])), lexical_distance(texts[a], texts[b])))
    order = manifest["order"]
    np.savez_compressed(output / f"{name}.npz", ids=order, normalized_embeddings=np.stack([estimated[i] for i in order]))
    write(output / f"{name}.json", {"model": MODELS[name][0], "revision": MODELS[name][1], "context_tokens": lengths,
                                   "pooling": "last nonpadding token", "normalization": "L2", "distance": "angular / pi"})


if __name__ == "__main__":
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("root", type=Path)
    p.add_argument("encoder", choices=MODELS)
    p.add_argument("--threads", type=int, default=4)
    args = p.parse_args()
    run(args.root, args.encoder, args.threads)
