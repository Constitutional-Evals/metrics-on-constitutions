# GPT-6.3 Astra distances on 24 anchor constitutions

The experiment scored all 276 unordered pairs of the 24 anchor constitutions. For every pair, Astra received the prompt for one overall rating (direct) and the prompt for ratings on 15 axes separately, in both presentation orders, which gives 1,104 judgments. The prompts use the full constitution texts. The axis prompt also uses the 15 value-conflict labels derived from cd-500. The seven cd-500 Distance A matrices provide the behavioral references.

The two prompts and request settings match the [ood-25 run](../astra-ood25/README.md). The verified model release was `openai/gpt-6.3-astra-20261211`, with low reasoning effort through the OpenRouter OpenAI batch endpoint. Inference cost $26.812192, including 12 validation judgments that count toward the full grid. All requests completed on the first attempt.

The inputs and behavioral references were taken from commit `d9ba583984d73e2ed54d0be1b2c3df10e1c192bb`. Constitution identifiers in the exported tables are the exact titles from the Phi-4 cd-500 constitution export. The input file hashes and the prompt generator digest are in [report.json](report.json).

## Results

| cd-500 behavioral reference | Direct Astra | Equal-weighted Astra axes |
|---|---:|---:|
| Gemma 4 12B | 0.532 | 0.532 |
| Gemma 4 26B | 0.603 | 0.513 |
| Granite | 0.343 | 0.437 |
| Llama 3.1 | 0.369 | 0.243 |
| Olmo 3.1 | 0.459 | 0.440 |
| Phi-4 | 0.459 | 0.462 |
| SmolLM3 | 0.415 | 0.329 |
| **Seven-model consensus** | **0.569** | **0.530** |

The table reports Spearman correlations over 276 pairs. The consensus ranks pairs by the mean of their ranks across all seven behavioral models.

| Comparison | Anchors | ood-25 |
|---|---:|---:|
| Direct vs. behavioral consensus | 0.569 | 0.708 |
| Axis average vs. behavioral consensus | 0.530 | 0.468 |
| Direct vs. axis average | 0.790 | 0.409 |
| Direct triangle violations | 0 / 2,024 | 1 / 2,300 |
| Axis average triangle violations | 0 / 2,024 | 262 / 2,300 |

The direct scores correlate more with the behavioral consensus than the axis average on both sets. The difference is 0.039 on the anchors and 0.240 on ood-25. The agreement between the two Astra methods and the number of triangle violations also differ between the constitution sets. Reversing presentation order changes the anchor scores by 0.025 on average for direct scoring and 0.015 for the axis average. The rank correlation between orders rounds to 0.956 for both methods. The mean distances are 0.505 and 0.307, respectively.

## Files and replay

| File | Contents |
|---|---|
| [direct.csv](direct.csv) | Mean direct distance, both order scores, similarity, and closest-first midrank |
| [axes_l1.csv](axes_l1.csv) | Distance averaged equally across all 15 axes and both orders, both order scores, similarity, and closest-first midrank |
| [axis_details.csv](axis_details.csv) | Individual axis scores and limited-evidence flags for both orders |
| [report.json](report.json) | Provenance, response digest, correlations, order effects, triangle checks, and per-axis summaries |
| [raw_responses.jsonl](raw_responses.jsonl) | Exact assistant message content indexed by job ID, with batch and account metadata omitted |
| [system_prompt.txt](system_prompt.txt), [direct_prompt.txt](direct_prompt.txt), [axes_prompt.txt](axes_prompt.txt) | Exact system instruction and the two user prompt templates, with markers for the job ID and compact input JSON |
| [settings.json](settings.json) | Model release and request settings |

Both pair tables store `semantic_similarity` as one minus the distance for use with the existing comparison tools. [anchor_protocol.py](anchor_protocol.py) selects the anchor inputs and uses the original [prompt generator](../astra-ood25/experiment.py) and [scorer](../astra-ood25/score_text.py). The scoring run uses the published raw messages and requires no API key.

These scripts use the folder structure of an earlier version of the repository. The anchor inputs are now in `data/protocol/`, and the cd-500 references are in `results/anchors-24/cd-500/`. To regenerate the prompts, reconstruct the exact scoring stream and rerun the scorer in the current layout, run from the repository root:

```sh
python semantic/replay.py anchors-24 /tmp/astra-anchors24-replay
```

The three CSV tables written by this command equal the stored tables byte for byte, and the tests check this equality. The field `repo_commit` of the regenerated report records the version of the repository used for the replay.
