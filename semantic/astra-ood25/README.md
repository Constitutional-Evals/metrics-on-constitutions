# GPT-6.3 Astra text-only distances on ood-25

This experiment measured all 300 unordered constitution pairs in the pinned ood-25 set. Each of the two prompts was run separately in both presentation orders for every pair, for 1,200 valid responses. The prompts supply the two full constitutions as JSON. The axis prompt also supplies the labels of the 15 value conflicts derived from cd-500. The behavioral Distance A matrices on cd-500 are used for comparison after scoring.

GPT-6.3 Astra was run through OpenRouter's OpenAI batch endpoint, with low reasoning effort and explicit prompt-cache mode without breakpoints. The verified release identifier was openai/gpt-6.3-astra-20261211. Twelve validation requests are included in the full count. The total inference cost was $15.662748, with zero inference retries. Inputs and behavioral references come from commit 396b24dd3126d8bdd44e6fa2477c926feea3f42f.

## Files

| File | Contents |
|---|---|
| [direct.csv](direct.csv) | Average of the two holistic Astra scores, individual order scores, and closest-first rank |
| [axes_l1.csv](axes_l1.csv) | Equal-weighted average of the 15 axis distances and both presentation orders, two order scores, and closest-first rank |
| [axis_details.csv](axis_details.csv) | Each axis's average and its two original scores, plus limited-evidence flags by order |
| [report.json](report.json) | Frozen inputs, response digest, behavioral comparisons, order effects, triangle checks, and axis summaries |

Both pair tables use the constitutions' exact titles and store 1 minus the distance as semantic_similarity for the existing local comparison interface. Ranks are midranks computed from the finalized distances.

## Results

Spearman correlations compare the 300 primary behavioral distances with the 300 Astra distances. The consensus is the ranking obtained from the mean of the seven behavioral model rank vectors.

| Behavioral reference | Direct Astra | Equal-weighted Astra axes |
|---|---:|---:|
| Gemma 4 12B | 0.720 | 0.479 |
| Gemma 4 26B | 0.720 | 0.521 |
| Granite | 0.584 | 0.415 |
| Llama 3.1 | 0.172 | 0.208 |
| Olmo 3.1 | 0.651 | 0.325 |
| Phi-4 | 0.670 | 0.330 |
| SmolLM3 | 0.196 | 0.169 |
| **Seven-model consensus** | **0.708** | **0.468** |

The two Astra rankings correlate at 0.409. The direct distances are substantially larger on average (0.600 versus 0.207). Reversing the constitution order changes scores by 0.028 on average for direct scoring and 0.017 for the axis average. Their rank correlations between orders are 0.967 and 0.954, respectively. On the symmetrized matrices, 1 of 2,300 constitution triples violates the triangle inequality for the direct method, compared with 262 for the axis average.

The direct method comes closer to the behavioral consensus on these data and produces a more nearly metric matrix. The axis average is less sensitive to order in absolute distance units, on its smaller distance scale. Astra flags limited textual evidence in at least one order for every pair on A11 and A13, for 296 pairs on A04, for 297 on A14, and for 294 on A15. All scores are retained with equal weights. The flags delimit interpretation of weakly supported axes.

## Exact prompts and assistant responses

- [system_prompt.txt](system_prompt.txt), [direct_prompt.txt](direct_prompt.txt), and [axes_prompt.txt](axes_prompt.txt) preserve the text of the system instruction and both user-prompt templates. The two marked fields receive the ordered job ID and compact JSON of the original pair inputs.
- [experiment.py](experiment.py) is the original prompt generator. Its SHA-256 is the protocol digest in report.json. It reads the already tracked constitution inputs and regenerates every user prompt. The archive avoids duplicating constitution metadata inside the prompt templates.
- [raw_responses.jsonl](raw_responses.jsonl) preserves the exact assistant message content, with one record containing job_id and content per request. The outer batch and account envelopes are omitted. [settings.json](settings.json) records the model and request settings.
- [replay_raw.py](replay_raw.py) reconstructs the exact JSONL scoring stream and checks its published digest. [score_text.py](score_text.py) regenerates the pair tables and comparison report.

These scripts were written for the repository layout before it was reorganized. To replay the scoring in the current layout, run from the repository root:

    python semantic/replay.py ood-25 /tmp/astra-ood25-replay

The wrapper points the unchanged scripts at the new locations of the inputs and runs the three steps (prepare, replay, score). The three CSV tables it writes equal the committed ones byte for byte; the tests check this.
