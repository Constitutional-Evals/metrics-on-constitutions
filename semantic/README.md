# Constitution text distances

We compare how semantic and behavioral methods organize constitutions. The
behavioral reference summarizes how seven language models respond to cd-500
dilemmas. The mean behavioral rank places each constitution pair relative to
the other pairs in the set. The text methods provide separate measurements of
wording, decision guidance, and value trade-offs.

| Experiment | Results and replay |
|---|---|
| Astra independent-pair scoring on 24 anchors and ood-25 | [Anchors](astra-anchors24/) and [ood-25](astra-ood25/) |
| Astra one-prompt anchor permutations with direct scores or all axes together | [One-prompt experiment](astra-anchors24-one-prompt/) |
| Astra one-prompt anchor permutations with one fresh session per axis | [Separate-axis experiment](astra-anchors24-axis-sessions/) |
| HiVES and Qwen angular distances on both original constitution sets | [Embeddings](embeddings/) |
| Four original–paraphrase–polarity triplets | [Controlled edits](controlled-edits/) and [constitution JSON](../data/constitutions/controlled-edits/) |

## Comparing global and local agreement

Spearman correlations with the seven-model cd-500 consensus for the original
runs and local embeddings are below. The consensus is formed by averaging each
pair's rank across models within a set. A correlation describes overlap between
geometries. Nearest-neighbor agreement evaluates a more local property.

| Method | Anchors | ood-25 |
|---|---:|---:|
| Astra direct, independent pairs | 0.569 | 0.708 |
| Astra 15 axes together, independent pairs | 0.530 | 0.468 |
| Astra direct, 24 anchors in one prompt | 0.569 | |
| Astra 15 axes together, 24 anchors in one prompt | 0.530 | |
| Astra separate axes, 24 anchors in one prompt per axis | 0.569 | |
| HiVES | 0.191 | 0.446 |
| Qwen | 0.597 | 0.403 |

On ood-25 the two independent-pair Astra methods have Spearman correlation
0.409. Most triangle violations in the axis average involved a persona as the
intermediate constitution. Each of those personas provides limited guidance on
much of the axis rubric. Across the anchor one-prompt permutations, the direct
rank correlations range from 0.938 to 0.956. The mean direct distance changes
from 0.505 in independent-pair scoring to 0.414 in the one-prompt setting.
Separating the axes raises between-permutation rank agreement compared with
scoring the axes together and preserves a closely related averaged ranking
(Spearman 0.970). Both protocols have nearly metric geometry on these anchors.
Details are archived with the studies linked above.

## Controlled edit comparison

Each triplet consists of an original constitution, a wording-and-style
paraphrase, and a wording-preserving change to a declared policy priority.
The originals come from ood-25. The primary check asks if the original is
closer to the paraphrase than to the polarity edit. HiVES passes in zero of
four triplets, Qwen in one, and Astra direct and separate-axis means in all
four. Both Astra methods assign zero distance to the paraphrases. Targeted
axis changes can be diluted by averaging. The Mathematical persona reversal
scores 0.700 directly and 0.032 on average across the 15 axes.

These results characterize the four specific triplets. The behavioral follow-up
uses the same inputs after local registration as `controlled-edits`. The
[registration instructions](controlled-edits/README.md#use-with-the-behavioral-experiments)
and manifest provide the inputs and decision checks.
