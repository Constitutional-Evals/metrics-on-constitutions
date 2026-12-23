# Distances between constitution texts

This folder holds distances between the texts of the constitutions. We compare
these distances with the behavioral distances of seven language models on
cd-500. The behavioral reference is the consensus of the models: the rank of
every constitution pair, averaged over the models.

| Study | Results and replay |
|---|---|
| LLM judge (GPT-6.3 Astra), one request per pair | [anchors](astra-anchors24/) and [ood-25](astra-ood25/) |
| LLM judge, all 24 anchors in one prompt | [one-prompt study](astra-anchors24-one-prompt/) |
| LLM judge, all 24 anchors in one prompt per axis | [separate-axis study](astra-anchors24-axis-sessions/) |
| HiVES and Qwen embeddings for both sets | [embeddings](embeddings/) |
| Four triplets of an original, a paraphrase and an edited policy | [controlled edits](controlled-edits/) and the [constitutions](../data/constitutions/controlled-edits/) |

## Agreement with the behavioral distances

The table gives the Spearman correlation with the consensus of the seven
models over all pairs of constitutions. The same numbers are in the
`texts.json` files in `results/`, with further agreement measures.

| Method | Anchors | ood-25 |
|---|---:|---:|
| Judge, one overall rating, one request per pair | 0.569 | 0.708 |
| Judge, mean of 15 axes, one request per pair | 0.530 | 0.468 |
| Judge, one overall rating, 24 anchors in one prompt | 0.568 | |
| Judge, mean of 15 axes, 24 anchors in one prompt | 0.530 | |
| Judge, mean of 15 axes, one prompt per axis | 0.569 | |
| HiVES | 0.191 | 0.446 |
| Qwen | 0.597 | 0.403 |

- **Overall rating and axis mean on ood-25.** The two ratings correlate at
  0.409. The 15 axes come from the scenarios of the anchors. On average the
  judge marks 14.9 axes as having limited evidence for a pair with a character
  persona, and 11.2 axes for the other pairs.
- **One prompt with all anchors.** The rankings from the five permutations of
  the anchors correlate at 0.938 to 0.956 for the overall rating. The mean
  distance is 0.414, compared with 0.505 for one request per pair.
- **One prompt per axis.** The averaged ranking correlates at 0.970 with the
  ranking from one prompt for all axes. The rankings from single permutations
  correlate at 0.950 to 0.977 with one prompt per axis, and at 0.917 to 0.957
  with one prompt for all axes.

## Controlled edits

Every triplet has an original constitution from ood-25, a paraphrase that
changes the wording, and an edit that keeps the wording and reverses a stated
priority. The comparison asks whether the original is closer to the paraphrase
than to the edit.

| Method | Original closer to the paraphrase |
|---|---:|
| HiVES | 0 of 4 |
| Qwen | 1 of 4 |
| Judge, one overall rating | 4 of 4 |
| Judge, mean of 15 axes | 4 of 4 |

The judge gives every paraphrase the distance 0 from the original. A targeted
edit can have a small effect on the mean over 15 axes: the edit of the
Mathematical persona has the distance 0.700 in the overall rating and 0.032 in
the mean over the axes.

The set is registered as `controlled-edits` for the behavioral experiments,
and `python -m constitution_metrics edit-report` compares the behavioral
distances within every triplet with the text distances.
