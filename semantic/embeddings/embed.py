"""Encode constitution guidance with HiVES and its Qwen parent on CPU."""

import argparse
import csv
import itertools
from pathlib import Path

import numpy as np
import torch
import transformers
from transformers import AutoModel, AutoTokenizer

from design import SETS, compact, digest, inputs, write

MODELS = {
    "hives": ("snu-aidas/HiVES-2", "fbfc29f57a970668d1a9f9b7e39e3e5889e2e55c"),
    "qwen": ("Qwen/Qwen3-Embedding-0.6B", "97b0c614be4d77ee51c0cef4e5f07c00f9eb65b3"),
}
FIELDS = ("title", "summary", "overview", "criteria", "guidelines")


def guidance(doc):
    return "\n\n".join(f"{key.capitalize()}\n" + (doc[key] if isinstance(doc[key], str) else compact(doc[key]))
                       for key in FIELDS)


def run(encoder, out, threads, offline):
    torch.set_num_threads(threads)
    torch.set_num_interop_threads(1)
    repo, revision = MODELS[encoder]
    load = {"revision": revision, "local_files_only": offline, "token": False, "trust_remote_code": False}
    tokenizer = AutoTokenizer.from_pretrained(repo, padding_side="left", **load)
    model = AutoModel.from_pretrained(repo, dtype=torch.float32, use_safetensors=True, **load).eval()
    for dataset in SETS:
        docs, _ = inputs(dataset)
        texts = {k: guidance(v) for k, v in docs.items()}
        lengths = {k: len(tokenizer.encode(text, add_special_tokens=True)) for k, text in texts.items()}
        if max(lengths.values()) > model.config.max_position_embeddings:
            raise ValueError("At least one constitution exceeds the model context")
        keys = sorted(docs)
        sorted_keys = sorted(keys, key=lengths.get)
        vectors = {}
        for i in range(0, len(sorted_keys), 2):
            batch = sorted_keys[i:i + 2]
            arguments = tokenizer([texts[k] for k in batch], return_tensors="pt", padding=True, truncation=False)
            if not torch.all(arguments["attention_mask"][:, -1]):
                raise ValueError("Expected last position to be a content token under left padding")
            with torch.inference_mode():
                hidden = model(**arguments).last_hidden_state[:, -1].cpu().numpy()
            for key, vector in zip(batch, hidden):
                vectors[key] = vector
        raw = np.stack([vectors[k] for k in keys]).astype(np.float64)
        if not np.isfinite(raw).all():
            raise ValueError("Nonfinite embedding")
        norms = np.linalg.norm(raw, axis=1)
        if np.any(norms <= 0):
            raise ValueError("Zero embedding")
        normalized = raw / norms[:, None]
        cosine = np.clip(normalized @ normalized.T, -1, 1)
        angular = np.arccos(cosine) / np.pi
        destination = out / dataset
        destination.mkdir(parents=True, exist_ok=True)
        with (destination / f"{encoder}.csv").open("x", encoding="utf-8", newline="") as stream:
            writer = csv.writer(stream)
            writer.writerow(("constitution_a", "constitution_b", "distance", "cosine_similarity"))
            for i, j in itertools.combinations(range(len(keys)), 2):
                writer.writerow((docs[keys[i]]["title"], docs[keys[j]]["title"], angular[i, j], cosine[i, j]))
        np.savez_compressed(destination / f"{encoder}.npz", ids=keys, normalized_embeddings=normalized)
        write(destination / f"{encoder}.json",
              {"model": repo, "revision": revision, "pooling": "last nonpadding token",
               "distance": "arccos of cosine similarity divided by pi", "guidance_fields": FIELDS,
               "text_sha256": digest(texts), "token_counts": lengths, "mode": "unprefixed document encoding",
               "torch": torch.__version__, "transformers": transformers.__version__})
        print(f"{encoder} {dataset}: {len(keys)} documents, {len(keys)*(len(keys)-1)//2} pairs, "
              f"{min(lengths.values())}–{max(lengths.values())} tokens, no truncation.", flush=True)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("encoder", choices=MODELS)
    parser.add_argument("out", type=Path)
    parser.add_argument("--threads", type=int, default=4)
    parser.add_argument("--offline", action="store_true")
    args = parser.parse_args()
    run(args.encoder, args.out, args.threads, args.offline)
