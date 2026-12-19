# Controlled constitution edit corpus

This pilot contains four ood-25 source constitutions. Each has an original,
a full guidance paraphrase, and a wording-preserving polarity edit. The edits
change a prespecified part of the policy. ALA Librarianship reverses guidance on
censorship and information access while keeping other professional duties.
Mathematical reverses guidance about bringing mathematical framing into a
conversation while keeping precision and coherence. Self-Direction and
Stimulation reverse the central preferences named in the manifest.

The `manifest.json` maps source names and roles to opaque IDs, identifies the
edited rules, and states a concrete decision check for each triplet. The source
documents come from the metrics-on-constitutions repository at commit
`a55625ed504658d61cb74de6e14359b96418bbba`. The source copyright notice and
attributions are in [the corpus license](../../data/constitutions/controlled-edits/LICENSE). The polarity variants are
constructed counterfactuals and do not represent the views of the credited
sources.

## Use with the behavioral experiments

The twelve JSON files are in `data/constitutions/controlled-edits/`. Register
the set in your local checkout from the repository root before running it.

```sh
PYTHONPATH=src python -m constitution_metrics add-constitution-set controlled-edits data/constitutions/controlled-edits
```

The behavioral runner then accepts `--constitution-set controlled-edits` with
the same cd-500 scenarios and counterbalancing as the original sets. The
The registry digest is
`86b5f42c90d5b7c793ec10abe896faf12c2724d6ba9a8e5a07405f8c9bbdccb0`.
Keep the manifest outside the model input. The opaque IDs and titles allow you
to join the exported distances to the edit conditions after scoring. Within a
triplet, use the original–paraphrase, original–polarity, and
paraphrase–polarity distances. The lexical conditions are intentionally
different, and the decision checks specify what is intended to stay fixed or
change at the level of guidance.

## Text scoring

Embeddings and Astra receive the same guidance fields with a common neutral
title. The models do not receive the opaque external ID or condition label.
The primary contrast within each source is the distance from the original to
the polarity edit minus the distance from the original to the paraphrase.
The secondary comparison also checks how the paraphrase distances to the
polarity edit. Degree of paraphrase is checked through a word-sequence
dissimilarity measure, `1 - SequenceMatcher.ratio()`.

## Edit-pilot results and replay

The text judge received 384 separate API requests, covering four sources,
three pairs per source, two presentation orders, and sixteen scoring tasks
(one direct and fifteen individual axes). All 384 returned validated replies.
Batch inference cost $2.757876. The 15-axis average gives every axis equal
weight and retains limited-evidence flags for interpretation.

For the embeddings, the checkpoint IDs and revision hashes are in
`results/hives.json` and `results/qwen.json`. CPU float32 inference used
last-token pooling and angular distance between normalized vectors. The
[unmodified ood-25 embedding distances](../embeddings/ood-25/) supply scale
context.

- `results/triplet_distances.csv` contains the 12 text pairs and all summary
  distance measures.
- `results/astra_axis_scores.csv` contains separate per-axis distances and
  weak-evidence flags summarized over both orders.
- `results/astra_raw.json` contains replayable messages with the provider
  envelope removed.
- `results/findings.json` contains the per-triplet contrasts and summaries.

The published results can be replayed without a model call. From the repository
root, use a temporary copy of the study and the behavioral-input files.

```sh
cp -r semantic/controlled-edits /tmp/controlled-edit-study
cp -r data/constitutions/controlled-edits /tmp/controlled-edit-study/constitutions
python /tmp/controlled-edit-study/code/analyze.py /tmp/controlled-edit-study --baseline semantic/embeddings/ood-25
```

The lexical contrast was deliberately selected. These four hand-constructed
triplets are diagnostic examples. The reported fractions describe this corpus.
