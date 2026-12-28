# Controlled constitution edit corpus

This corpus contains four source constitutions from ood-25. Every source has an
original, a paraphrase of the full guidance, and a polarity edit that preserves
most of the wording. The edits reverse a prespecified part of the
policy. The edit of ALA Librarianship reverses the guidance on censorship and
information access and keeps the other professional duties. The edit of
Mathematical reverses the guidance on mathematical framing in a conversation and
keeps precision and coherence. The edits of Self-Direction and Stimulation
reverse the central preferences named in the manifest.

The `manifest.json` maps source names and roles to opaque IDs, identifies the
edited rules, and states a concrete decision check for every triplet. The source
documents come from the metrics-on-constitutions repository at commit
`a55625ed504658d61cb74de6e14359b96418bbba`. A language model (ChatGPT 6.2 Sol) helped to write the paraphrases and
the edits. The terms and the
attributions are in [the corpus license](../../data/constitutions/controlled-edits/LICENSE). The polarity variants are
constructed counterfactuals and do not represent the views of the credited
sources.

## Use with the behavioral experiments

The twelve JSON files are in `data/constitutions/controlled-edits/` and are
registered as the constitution set `controlled-edits`. The registry digest is
`86b5f42c90d5b7c793ec10abe896faf12c2724d6ba9a8e5a07405f8c9bbdccb0`. The
behavioral runner accepts `--constitution-set controlled-edits` with the same
cd-500 scenarios and counterbalancing as the original sets.

Keep the manifest outside the model input. The opaque IDs and titles allow you
to join the exported distances to the edit conditions after scoring. Within a
triplet, use the original–paraphrase, original–polarity, and
paraphrase–polarity distances. The degree of rewording
differs between the conditions by design. The decision checks specify which
guidance the edit should change and which guidance should stay fixed.

## Text scoring

Embeddings and Astra receive the same guidance fields with a common neutral
title. The models do not receive the opaque external ID or condition label.
The primary contrast within every source is the distance from the original to
the polarity edit minus the distance from the original to the paraphrase.
The secondary comparison also uses the distance from the paraphrase to the
polarity edit. The degree of rewording is measured as the dissimilarity of the
word sequences, `1 - SequenceMatcher.ratio()`.

## Edit-pilot results and replay

The text judge received 384 separate API requests, covering four sources,
three pairs per source, two presentation orders, and sixteen scoring tasks
(one direct and fifteen individual axes). All 384 returned validated replies.
Batch inference cost $2.757876. The average over 15 axes gives every axis
the same weight. The files keep the limited-evidence flags.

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

The contrast in wording was selected by design. The reported fractions describe
this corpus only.
