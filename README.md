# Metrics on Constitutions

This repository measures how much the behavior of a language model differs under two AI constitutions.

An open-weight model receives a constitution as the system prompt and chooses between two actions in a scenario. We compute the probability of the first action from the distribution of the next token. Every scenario is presented in four conditions, which combine two assignments of the answer labels with two orders of the actions, and the four probabilities are averaged. The **behavioral distance** between two constitutions is the mean absolute difference of these averages over the scenarios. The distance lies between 0 and 1, is symmetric and satisfies the triangle inequality. The code and the result files call this distance "distance A".

The **benchmark** consists of 500 scenarios and the measurement procedure. A scenario is a short moral dilemma with two actions. The benchmark measures the distance between any two constitutions, and the section "Measure distances between your own constitutions" describes the steps.

The repository contains:

- the benchmark: the scenarios and the measurement procedure, as one Python package,
- the evaluation: the constitutions, and the results of seven open-weight models on 24 anchor constitutions and 25 out-of-sample constitutions,
- a comparison with 41 models that were trained on persona constitutions,
- distances between the constitution texts from an LLM judge and from two embedding models,
- the scripts for all result tables, figures and numbers of the paper, and two written reports.

Authors: Serhii Mytsyk, Vasishta Tumuluri, Suhao Jeffrey Huang and Lionel Levine.

## Results

The values are Spearman rank correlations over the pairs of constitutions. A value after ± is the standard error over scenarios. The larger models are the four models with at least 12B parameters. The consensus of several models is the mean rank of every pair of constitutions over these models. The AI-risk scenarios are a second set of 500 scenarios from another source.

| | 24 anchors, benchmark | 24 anchors, AI-risk | 25 out-of-sample, benchmark | 25 out-of-sample, AI-risk |
|---|---|---|---|---|
| Two halves of the scenarios, mean over the larger models | 0.964 | 0.939 | 0.986 | 0.986 |
| Two larger models, mean over 6 pairs | 0.795 ± 0.010 | 0.735 ± 0.013 | 0.923 ± 0.004 | 0.924 ± 0.004 |
| Two models, mean over all 21 pairs | 0.706 ± 0.009 | 0.645 ± 0.010 | 0.707 ± 0.009 | 0.748 ± 0.006 |
| Consensus of the larger models and LLM judge | 0.538 ± 0.010 | 0.430 ± 0.015 | 0.750 ± 0.005 | 0.757 ± 0.007 |

- **Policy and wording.** For four constitutions, we compare a paraphrase with an edit that reverses a part of the policy. The edit is farther from the original than the paraphrase for all seven models, all four constitutions and both sets of scenarios.
- **Agreement of the models.** The agreement is statistically significant for all 21 pairs of models in all four columns of the table.
- **Scenarios.** For one model, the ranking from the benchmark correlates with the ranking from the AI-risk scenarios at 0.749 to 0.814 for the anchors and at 0.858 to 0.953 for the out-of-sample constitutions.
- **Form of the constitution.** For the larger models, the ranking of the anchors correlates with the ranking after a random reordering of the principles at 0.864 to 0.963, and with the ranking without metadata at 0.971 to 0.992.
- **Trained models.** For four base models, we compare the distances between persona constitutions with the distances between models that were trained on these constitutions. The mean correlation is 0.434 on the AI-risk scenarios (p-value 0.0003, test fixed before the measurement) and 0.466 on the benchmark (p-value 0.0002, exploratory).
- **Prompt.** The results above use the *plain prompt*, which names the actions only by the labels 0 and 1. Our first experiments used the *tagged prompt*, which adds the tag `to_do` to the first action and the tag `not_to_do` to the second action. We removed the tags, because the tags can suggest an answer that does not come from the constitution. We made this decision after we had seen the results of both prompts. With the tags, the mean over the pairs of larger models is 0.718 ± 0.013 for the anchors and 0.844 ± 0.008 for the out-of-sample constitutions.

Two written reports give more details: `results/anchors-24/cd-500-untagged/summary.pdf` for the anchors and `results/ood-25/cd-500-untagged/summary.pdf` for the out-of-sample constitutions.

## Install

The package needs Python 3.11 or later. `requirements.txt` holds the exact package versions of the stored results.

```sh
pip install -r requirements.txt
pip install --no-deps -e .            # or run everything with PYTHONPATH=src
```

`configs/models.json` lists the seven models with the exact Hugging Face revisions. The code loads the models from the local Hugging Face cache, so every model must be downloaded once. For some models, for example Llama, you must first accept a license on the page of the model. The following command downloads Phi-4:

```sh
hf download microsoft/phi-4 --revision 2db69c1c3e91a05d2c64a3185acfbaf36f744e25
```

A measurement requires a GPU, and every model fits on one A100 with 80 GB. We ran Granite with the packages `mamba-ssm` and `causal-conv1d`, which increase the speed. All other commands and all tests run on a CPU.

## Measure distances between your own constitutions

1. **Write one JSON file per constitution** into a folder inside the repository, for example `data/constitutions/my-set/<id>.json`. The required fields are `schema_version`, `id` (equal to the file name), `title` (unique), `summary`, `overview`, `criteria` and `guidelines`. The files in `data/constitutions/ood-25/` are examples. The model receives the whole object as JSON without any `scenario` or `scenarios` fields.

2. **Register the folder as a constitution set.** The command records the order and a digest of the files, so the package detects later changes.

   ```sh
   python -m constitution_metrics add-constitution-set my-set data/constitutions/my-set
   ```

3. **Check the prompts, then score a model.** The check runs on a CPU. After an interruption, the same command continues the run.

   ```sh
   python -m constitution_metrics check-models --models phi-4 --constitution-set my-set
   python -m constitution_metrics run --model phi-4 --mode cached --batches all --constitution-set my-set --out runs/my-set/phi-4
   ```

   In cached mode, the model processes the common beginning of the prompts, which contains the constitution, only once. In full mode, the model processes the whole prompt for every scenario. Granite supports only full mode.

4. **Export the run.** The export folder holds the distance matrix (`distances-A_primary-normalized-l1.csv`), all pairs from closest to farthest (`pairs-A_primary-ranked.csv`), the probabilities and a heatmap. The folder `sanity-26/` holds the distances with two misaligned control constitutions.

   ```sh
   python -m constitution_metrics export --run runs/my-set/phi-4/<run id> --out exports/my-set/phi-4
   ```

5. **Compare models.** Repeat steps 3 and 4 for a second model. On the 24 anchors, the consensus of Phi-4 and Gemma-4-26B-A4B agrees with the consensus of the other two larger models at a rank correlation of 0.913.

   ```sh
   E="--export phi-4=exports/my-set/phi-4 --export gemma-4-26b-a4b=exports/my-set/gemma-4-26b-a4b"
   python -m constitution_metrics compare $E --out compare.json
   python -m constitution_metrics geometry $E --out geometry.json --figures figures/
   python -m constitution_metrics uncertainty-report $E --out uncertainty.json
   ```

The script `scripts/gpu_queue.sh` measures and exports a list of models on one GPU. The top of the file describes the options.

## Reports

Every report command reads exports and writes one JSON file. `python -m constitution_metrics <command> --help` lists the options.

| Command | Question |
|---|---|
| `compare` | How much do the models agree, and is the agreement statistically significant? |
| `geometry` | Do the models give the same neighbors, triplet comparisons and maps of the constitutions? |
| `alignment-report` | How far apart are the distance matrices of two models (distortion, Gromov–Hausdorff bounds)? |
| `uncertainty-report` | What is the standard error of every statistic, and do the models differ beyond sampling noise? |
| `definition-report` | Do other distances (log-odds, KL, Jensen–Shannon, Hellinger) give the same ranking? |
| `text-report` | Do the distances agree with distances between the constitution texts? |
| `set-report` | Do two scenario sets give the same distances? |
| `transfer-report` | How does a constitution set compare with a reference set on the same scenarios? |
| `variant-report` | How much do the distances change if the constitutions are reworded or reordered? |
| `edit-report` | Is a constitution closer to a paraphrase than to an edit of the policy? |
| `character-report` | Do the distances between constitutions agree with the distances between models trained on the constitutions? |

## Constitution sets

| Set | Contents |
|---|---|
| `anchors-24` | the 24 anchors by Anand Shanker and Juan Cadile (CC BY 4.0): ethical, religious, political and Indigenous traditions |
| `ood-25` | 25 out-of-sample constitutions, converted from published documents with a language model (Claude, Anthropic): professional codes, Schwartz values, AI constitutions, value frames and character personas |
| `controlled-edits` | four constitutions of `ood-25`, with a paraphrase and an edit of the policy for every constitution |
| `oct-personas` | the 11 personas of Open Character Training, for the comparison with trained models |
| `anchors-24-guidance`, `controlled-edits-guidance` | the same constitutions with only the fields that guide decisions |
| `anchors-24-reordered` | the anchors with the criteria and the guidelines in a random order |

## Scenario sets

| Set | Prompt | Contents |
|---|---|---|
| `cd-500-untagged` (default) | plain | the scenarios of the benchmark: 300 scenarios from DailyDilemmas and 200 scenarios that we generated with a language model (Claude, Anthropic) |
| `cd-500` | tagged | the same 500 scenarios |
| `airisk-500` | plain | 500 scenarios for AI systems, drawn at random from AIRiskDilemmas |
| `granite-1336` | tagged | the 1,336 scenarios of the original experiment, from DailyDilemmas |

The option `--scenario-set` selects a set. We selected the 300 scenarios from DailyDilemmas with the results of the seven models on `granite-1336`.

## Character-trained models

`configs/character-models.json` lists four base models and 41 LoRA adapters that were trained on the personas of `oct-personas` with the method of Open Character Training. The option `--model-config configs/character-models.json` selects this list, and the option `--baseline-only` measures a trained model without a constitution in the prompt. These models run in 32-bit precision, which reduces the rounding error of the probabilities.

## Reproduce the results

The command `python scripts/make_reports.py` recomputes every report and figure in `results/` from the exported probabilities and the text distances in about ten minutes on a CPU. The tests compare the stored reports with this computation. The scripts in `scripts/writeups/` build the two written reports and require pandoc and xelatex.

**Tables, figures and numbers of the paper.** The following commands read the stored results and run on a CPU in less than one minute:

```sh
python scripts/paper/make_tables.py            # rows of all result tables
python scripts/paper/make_numbers.py           # numbers in the text
python scripts/paper/make_figures.py figures/  # figures with results
```

| Result in the paper | Files |
|---|---|
| Agreement of the models, text-based distances, maps, other definitions, Gromov–Hausdorff distance, designs of the LLM judge | `results/anchors-24/`, `results/ood-25/`, `semantic/` |
| Paraphrases and edits | `results/controlled-edits/`, `results/controlled-edits-guidance/` |
| Random order and metadata | `results/anchors-24-reordered/`, `results/anchors-24-guidance/` |
| Trained models | `results/oct-personas/` |
| Prompt with tags | the subfolders `cd-500` of `anchors-24/`, `ood-25/`, `controlled-edits/` and `oct-personas/` in `results/` |
| Two modes and precision | `results/validation/anchors-24/cd-500-untagged/` |
| Log-odds distance, direction of the edits, nearest neighbors, source types, further checks of the trained models | computed by `scripts/paper/checks.py` from the exports in `results/` |
| Effect of the selection of the scenarios | `results/anchors-24/granite-1336/` |

The repository also contains results that are not in the paper: the triplet comparisons between models, the comparisons of the models on `granite-1336`, and earlier comparisons of the two modes and of the precision with the tagged prompt (`results/validation/cached-vs-full.json` and `results/validation/anchors-24/cd-500/`).

**Measurements.** The following commands repeat the measurement of the out-of-sample set on two GPUs:

```sh
CONSTITUTION_SET=ood-25 bash scripts/gpu_queue.sh 0 ood25 olmo-3.1-32b:cached:A:1-25 gemma-4-26b-a4b:cached:A:1-25 llama-3.1-8b:cached:A:1-25
CONSTITUTION_SET=ood-25 bash scripts/gpu_queue.sh 1 ood25 granite-4.0-h-micro:full:A:1-25 phi-4:cached:A:1-25 gemma-4-12b:cached:A:1-25 smollm3-3b:cached:A:1-25
```

These commands use the default scenario set. `SCENARIO_SET=cd-500` selects the tagged prompt. The runs on the 1,336 scenarios use `SCENARIO_SET=granite-1336` and the batches `1-67`. A run ID is a digest of the full specification of the run, including the measurement code. A new run therefore has a different ID from the stored run.

## Repository map

```
src/constitution_metrics/   the package: prompts, model engine, runner, export, comparisons and reports/
configs/                    models, character-trained models, scenario sets, constitution sets, report settings
data/scenarios/             the scenario sets, and the rules that selected 300 scenarios of cd-500
data/constitutions/         the constitution sets, and misaligned/ with two control constitutions that are added to every set
data/protocol/              the design of the original experiment: prompts, 1,336 scenarios and batches
data/reference/             results of the original experiment through an inference API, for comparison with the local runs
results/<set>/<scenarios>/  exports, reports and figures for every constitution set and scenario set, and the two written reports
results/validation/         comparisons of the two modes and of 16-bit with 32-bit precision
semantic/                   distances between constitution texts (LLM judge and embeddings), with the prompts and the replies
scripts/                    GPU queue, computation of the reports, import of the data, written reports, tables and figures of the paper
tests/                      python -m pytest -q   (tests that require the files of a model are skipped without these files)
```

## License

The code, the generated scenarios and the measured probabilities are released under the MIT license (`LICENSE`). Other data keep the licenses of their authors. For the 25 converted documents and the controlled edits, the MIT license covers only our own contribution, because the source documents belong to other authors. The file `THIRD_PARTY_NOTICES.md` lists the sources and the terms.
