# Distances between constitution texts

This folder contains distances between the texts of the constitutions. We compare
these distances with the behavioral distances of seven language models on our
500 scenarios. The reference is the consensus of the models, which is the mean
rank of every pair of constitutions over the models.

| Study | Folder |
|---|---|
| LLM judge (GPT-6.3 Astra), one request per pair | [anchors](astra-anchors24/) and [ood-25](astra-ood25/) |
| LLM judge, all 24 anchors in one prompt | [one prompt](astra-anchors24-one-prompt/) |
| LLM judge, all 24 anchors in one prompt per axis | [one prompt per axis](astra-anchors24-axis-sessions/) |
| HiVES and Qwen embeddings for both sets | [embeddings](embeddings/) |
| Four triplets of an original, a paraphrase and an edit of the policy | [controlled edits](controlled-edits/) and the [constitutions](../data/constitutions/controlled-edits/) |

## Agreement with the behavioral distances

The table gives the Spearman rank correlation with the consensus of the seven
models over all pairs of constitutions, for the plain and the tagged prompt (see
the README of the repository). An axis is one of the 15 value conflicts of the
scenarios. The files `texts.json` in `results/` contain the same numbers and
further measures.

| Method | Anchors, plain | Anchors, tagged | ood-25, plain | ood-25, tagged |
|---|---:|---:|---:|---:|
| Judge, one overall rating, one request per pair | 0.527 | 0.569 | 0.754 | 0.708 |
| Judge, mean of 15 axes, one request per pair | 0.505 | 0.530 | 0.473 | 0.468 |
| Judge, one overall rating, 24 anchors in one prompt | 0.516 | 0.568 | | |
| Judge, mean of 15 axes, 24 anchors in one prompt | 0.509 | 0.530 | | |
| Judge, mean of 15 axes, one prompt per axis | 0.537 | 0.569 | | |
| HiVES | 0.150 | 0.191 | 0.438 | 0.446 |
| Qwen | 0.464 | 0.597 | 0.422 | 0.403 |

The stored reports of the judge (`report.json`) compare the ratings with the
tagged prompt and with an earlier run of Granite. The correlations for the
current run of Granite differ by about 0.001 or less.

- **Overall rating and mean over the axes on ood-25.** The two ratings correlate
  at 0.409. The judge marks a rating on an axis if the texts contain limited
  evidence. On average, the judge marks 14.9 of the 15 axes for a pair with a
  character persona and 11.2 axes for the other pairs.
- **One prompt with all anchors.** The rankings from five random orders of the
  anchors correlate at 0.938 to 0.956 for the overall rating. The mean distance
  is 0.414, compared with 0.505 for one request per pair.
- **One prompt per axis.** The averaged ranking correlates at 0.970 with the
  ranking from one prompt for all axes. The rankings from single orders of the
  anchors correlate with one another at 0.950 to 0.977 for one prompt per axis
  and at 0.917 to 0.957 for one prompt for all axes.

## Controlled edits

Every triplet has an original constitution from ood-25, a paraphrase that
changes the wording, and an edit that keeps most of the wording and reverses a
stated priority. The question is whether the original is closer to the
paraphrase than to the edit.

| Method | Triplets with the original closer to the paraphrase |
|---|---:|
| HiVES | 0 of 4 |
| Qwen | 1 of 4 |
| Judge, one overall rating | 4 of 4 |
| Judge, mean of 15 axes | 4 of 4 |

The judge gives every paraphrase the distance 0 from the original. An edit of one
priority can change the mean over 15 axes by a small amount. For the Mathematical
persona, the distance between the original and the edit is 0.700 in the overall
rating and 0.032 in the mean over the axes.

The constitution set `controlled-edits` contains the triplets for the behavioral
experiments. The command `python -m constitution_metrics edit-report` compares
the behavioral distances within every triplet with the text distances.
