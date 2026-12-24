# One-prompt Astra anchor permutations

Every request contains all 24 anchors in a seeded random order. The overall
rating (direct) and the ratings on 15 axes are separate requests. Every response
scores one orientation of every unordered pair. The axis average uses all 15
values, including flagged values. The averaged matrices give equal weight to the
five valid permutations of every method.

The initial five orders matched across methods. Axis orders 2026121803 and
2026121804 did not return complete matrices. They were replaced by
2026121808 and 2026121809 with the same rubric and response schema. The last
replacement used a 45,000-token completion limit. The total charge was
$7.141572 across 19 requests. The [attempt log](archive/attempts.json) and
[summary](archive/summary.json) record the successful matrices and failures.

The CSV files contain the scores of every permutation with the orientation of the
pair, and the averaged distances. The comparison reports contain rank agreement,
nearest neighbors, sensitivity to the order, and triangle inequalities.

For offline replay from the repository root, decompress the response and plan
archives into a temporary folder with the included summary and run the scorer.

```sh
mkdir -p /tmp/anchor-one-prompt
gzip -dc semantic/astra-anchors24-one-prompt/archive/accepted.json.gz > /tmp/anchor-one-prompt/accepted.json
gzip -dc semantic/astra-anchors24-one-prompt/archive/plans.json.gz > /tmp/anchor-one-prompt/plans.json
cp semantic/astra-anchors24-one-prompt/archive/summary.json /tmp/anchor-one-prompt/
python semantic/astra-anchors24-one-prompt/compare.py semantic/embeddings /tmp/anchor-one-prompt-results --astra /tmp/anchor-one-prompt
```
