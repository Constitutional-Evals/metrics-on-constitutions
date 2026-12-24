# Astra anchors with one session per axis

GPT-6.3 Astra received 75 independent requests, one for every combination of 15
value axes and five permutations of the 24 anchor constitutions. Every session
contained all 24 anchors in one user prompt and scored all 276 unordered pairs
on one axis. The five orders match the earlier runs with one overall rating in
one prompt. The constitution that appears first in the prompt is the first
constitution of the pair. Across the five permutations, 261 of 276 pairs
appeared in both orientations.

All 75 requests validated on the first attempt. The model returned 20,700
pair-axis judgments and reported a total charge of $22.70710. Every axis
score has a limited-evidence flag. The per-permutation
distances give equal weight to all 15 axes, including flagged scores.
The published matrix averages those distances equally over all five
permutations.

| Diagnostic | All axes in one session | One session per axis |
|---|---:|---:|
| Mean distance | 0.301 | 0.315 |
| Spearman range between permutations | 0.917–0.957 | 0.950–0.977 |
| Mean absolute pairwise score change between permutations | 0.0263 | 0.0186 |
| Spearman agreement with the behavioral consensus | 0.530 | 0.569 |
| Triangle violations in the averaged matrix | 0 / 2,024 | 1 / 2,024 |

The two averaged rankings correlate at 0.970 and give the same nearest neighbor
for 19 of 24 constitutions. The rankings correlate at 0.932–0.964 in the three
identical permutations completed by both protocols. On these three
permutations the mean absolute pairwise score change is 0.0205 with all axes
in one session and 0.0185 with one session per axis. Some axis rankings are
more sensitive than the average over the axes. For example, the matched
comparison on A05 (honesty vs kindness and harmony) is 0.572. In the runs with
one session per axis, the average score change is 0.0191 if the orientation of
the pair is fixed and 0.0181 if the orientation is reversed. Both comparisons
also vary the order of the other constitutions. The single triangle violation in
the averaged matrix has an excess of 0.0089.

[axes_l1.csv](axes_l1.csv) contains the published averaged distance.
[axis_details.csv](axis_details.csv) contains the 15 component means and
evidence-flag counts. [replicates.csv](replicates.csv) contains the
scores of all five permutations with the orientation of the pair. [report.json](report.json)
contains model-by-model and matched-order comparisons. The exact assistant
messages are gzip-compressed in [raw_responses.jsonl.gz](raw_responses.jsonl.gz).
[plan.json](plan.json) records the input orders, axis labels, output cap,
and prompt digests. [axis_sessions.py](axis_sessions.py) reconstructs the
prompts from the constitution files of the repository.

Replay the archived scores and comparisons from the repository root without
an API call.

```sh
python semantic/astra-anchors24-axis-sessions/score.py semantic/astra-anchors24-axis-sessions /tmp/astra-axis-session-results
```
