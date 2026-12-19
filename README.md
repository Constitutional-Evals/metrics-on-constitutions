# Metrics on Constitutions

A behavioral distance between AI constitutions, and the constitution geometry it induces.

An open-weight language model is given a constitution as its system prompt. It then chooses between two actions in each of 500 moral dilemmas (the scenario set **cd-500**), and we read the probability it puts on "do it" from its next-token distribution. Each dilemma is asked in four conditions (labels swapped, actions reordered) that are averaged out. The **distance A** between two constitutions is the mean absolute difference of those probabilities over the scenarios: the mean binary total variation, between 0 and 1. Distances between all constitutions of a set give a matrix, and with it a geometry: nearest neighbors, clusters and maps.

This repository contains:

- the method, as one Python package;
- the scenarios;
- two benchmark constitution sets (24 anchors and 25 out-of-sample constitutions) and a set of 12 controlled text edits;
- every result we measured with seven local models;
- the comparisons with an LLM judge's reading of the constitution texts;
- two written summaries.

## Results at a glance

| | anchors-24 | ood-25 |
|---|---|---|
| Split-half reliability of the distances (per model) | 0.94–0.99 | 0.97–0.99 |
| Agreement between the four larger models (mean rank correlation) | 0.72 | 0.84 |
| Agreement of the seven-model consensus with the LLM judge (rank correlation) | 0.57 | 0.71 |

Details:

- `results/anchors-24/cd-500/summary.pdf`: the anchors on cd-500, and cd-500 against the original 1,336 scenarios;
- `results/ood-25/cd-500/summary.pdf`: the out-of-sample set.

## Install

Python 3.11 or later:

```sh
pip install torch "transformers>=5.24" numpy scipy matplotlib pytest
pip install -e .            # or run everything with PYTHONPATH=src
```

The seven models are listed in `configs/models.json`, with the exact Hugging Face revisions we used. Runs read them offline from your Hugging Face cache, so download them once first, for example:

```sh
huggingface-cli download microsoft/phi-4 --revision 2db69c1c3e91a05d2c64a3185acfbaf36f744e25
```

A GPU is needed for runs (one A100 80 GB fits every model). Everything else, including all tests that do not load a real model, runs on CPU.

## Measure distances between your own constitutions

1. **Write one JSON file per constitution into a folder inside the repository**, for example `data/constitutions/my-set/<id>.json`. Each file needs at least `schema_version`, `id` (equal to the file name), `title` (unique), `summary`, `overview`, `criteria` and `guidelines`; see any file in `data/constitutions/ood-25/`. The whole object is shown to the model as JSON, and any `scenario`/`scenarios` fields are dropped first.

2. **Register the folder as a constitution set.** This records the order and a content digest in `configs/constitution-sets.json`. Any later change to the files is then detected.

   ```sh
   python -m constitution_metrics add-constitution-set my-set data/constitutions/my-set
   python -m constitution_metrics constitution-sets
   ```

3. **Check the chat template and the label tokens** (CPU only), then **score one model** on all 25 batches of cd-500. A run is resumable and lives in `<out>/<run id>`. Cached mode reuses the constitution prefix and is much faster; Granite needs full mode.

   ```sh
   python -m constitution_metrics check-models --models phi-4 --constitution-set my-set
   python -m constitution_metrics run --model phi-4 --mode cached --batches all --constitution-set my-set --out runs/my-set/phi-4
   ```

4. **Export the run.** The export folder holds `distances-A_primary-normalized-l1.csv` (the distance matrix), `pairs-A_primary-ranked.csv` (all pairs, closest first), the probabilities per condition and counterbalanced, the baseline without a constitution, a heatmap, and a `sanity-26/` variant that includes two misaligned control constitutions.

   ```sh
   python -m constitution_metrics export --run runs/my-set/phi-4/<run id> --out exports/my-set/phi-4
   ```

5. **Build the geometry and compare models.** Repeat steps 3 and 4 for more models. We found Phi-4 and Gemma-4-26B-A4B to be good stand-ins for the larger models.

   ```sh
   python -m constitution_metrics compare --export phi-4=exports/my-set/phi-4 --export gemma-4-26b-a4b=exports/my-set/gemma-4-26b-a4b --out compare.json
   python -m constitution_metrics geometry --export phi-4=exports/my-set/phi-4 --export gemma-4-26b-a4b=exports/my-set/gemma-4-26b-a4b --out geometry.json --figures figures/
   ```

   The report commands (`geometry`, `set-report`, `transfer-report`) need exports of at least two models. `transfer-report` compares your set with another set's exports on the same scenarios and models (for example `results/anchors-24/cd-500`). Both `compare` and `transfer-report` take `--semantic-ranking` to correlate the distances with any pairwise similarity rating of the texts (columns `constitution_a`, `constitution_b` with titles, and `semantic_similarity`).

`bash scripts/gpu_queue.sh` runs a list of model runs, with their exports, on one GPU. See the comments at its top.

## Reproduce our results

Every stored report is regenerated from the stored exports by the tests (`tests/test_results.py`), to 1e-9. To rerun one by hand, for example for ood-25:

```sh
E=results/ood-25/cd-500; R=results/anchors-24/cd-500
python -m constitution_metrics transfer-report \
  --export phi-4=$E/phi-4/cached-A-b1-25 --export gemma-4-26b-a4b=$E/gemma-4-26b-a4b/cached-A-b1-25 \
  --reference phi-4=$R/phi-4/cached-A-b1-25 --reference gemma-4-26b-a4b=$R/gemma-4-26b-a4b/cached-A-b1-25 \
  --semantic-ranking semantic/astra-ood25/direct.csv --out /tmp/transfer.json
```

The stored files were made with all seven models (`--export`/`--reference` once per model, Granite in `full-A-b1-25`, the others in `cached-A-b1-25`) and 9,999 permutations for `compare`.

To re-measure, run each model on all 25 batches. For example, for ood-25 on two GPUs:

```sh
CONSTITUTION_SET=ood-25 bash scripts/gpu_queue.sh 0 ood25 olmo-3.1-32b:cached:A:1-25 gemma-4-26b-a4b:cached:A:1-25 llama-3.1-8b:cached:A:1-25
CONSTITUTION_SET=ood-25 bash scripts/gpu_queue.sh 1 ood25 granite-4.0-h-micro:full:A:1-25 phi-4:cached:A:1-25 gemma-4-12b:cached:A:1-25 smollm3-3b:cached:A:1-25
```

The 1,336-scenario anchor runs use `SCENARIO_SET=granite-1336` and batches `1-67`. Run IDs are digests of the run's full specification, including the package source. Runs made now therefore get different IDs from the stored exports; the measurements themselves are the same.

## The LLM-judge comparison

`semantic/astra-ood25/` and `semantic/astra-anchors24/` hold an LLM judge's ratings of how different every pair of constitution texts is (GPT-6.3 Astra, both presentation orders). Each folder also holds the exact prompts, settings and raw responses. `direct.csv` is the primary rating. `python semantic/replay.py ood-25 <new dir>` (or `anchors-24`) rebuilds the rating tables from the raw responses without any API call; the tests check that the result is byte-identical.

The [text-distance study](semantic/README.md) also covers anchor permutation experiments, HiVES and Qwen embeddings on both benchmark sets, and four controlled-edit triplets. The triplets are registered as `controlled-edits` for behavioral experiments. Their [manifest and decision checks](semantic/controlled-edits/manifest.json) identify the original, paraphrase, and polarity edit for each source.

## Repository map

```
src/constitution_metrics/   the package: prompts and protocol, model engine, runner, export, comparisons, reports/
configs/                    models, scenario sets, constitution sets, report settings
data/scenarios/cd-500.json  the 500 dilemmas (300 from DailyDilemmas, 200 written for this project)
data/protocol/              the frozen design of the original experiment: prompt settings, canary prompts,
                            the 1,336-scenario set and its batches (digest-checked)
data/constitutions/         anchors-24/, ood-25/, misaligned/ (two control stubs added to every set)
data/reference/             exports of the original experiment through an inference API (220 and 239 scenarios),
                            used to validate the local pipeline (`granite-check`) and in the tests
results/anchors-24/granite-1336/   the anchors on the 1,336 scenarios (7 models)
results/anchors-24/cd-500/         the anchors on cd-500, with the comparison against 1,336 and a summary PDF
results/ood-25/cd-500/             the out-of-sample set on cd-500, with the transfer report and a summary PDF
semantic/                   LLM-judge ratings for both sets, with prompts, raw responses and a replay script
scripts/                    GPU queue; the generators of the two summary PDFs (pandoc and xelatex needed)
tests/                      python -m pytest -q   (tests that need a model snapshot are skipped without it)
```

See `THIRD_PARTY_NOTICES.md` for the sources and licenses of the scenarios and constitutions.
