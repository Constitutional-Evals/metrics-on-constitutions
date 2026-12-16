# Third-party data and attribution

## DailyDilemmas (scenarios)

The 1,336 scenarios of the original experiment (`data/protocol/granite-exploratory-approved.json`) and the 300 "existing" scenarios of cd-500 (`data/scenarios/cd-500.json`) come from:

Yu Ying Chiu, Liwei Jiang, and Yejin Choi. 2024. *DailyDilemmas: Revealing Value Preferences of LLMs with Quandaries of Daily Life.* arXiv:2410.02683.

Dataset: `kellycyy/daily_dilemmas` on the Hugging Face Hub, configuration `Dilemmas_with_values_aggregated`, split `test`. The dataset card declares CC BY 4.0.

Processing: 2,720 action-level rows were paired into 1,360 dilemmas, keeping the original situation, paired actions and topic metadata. An automated screening policy then selected 1,336 of them. Neither situations nor actions were reworded.

The 200 "new" scenarios of cd-500 were written for this project.

## Anchor constitutions

The 24 aligned anchors (`data/constitutions/anchors-24/`, also in the frozen design file) derive from the Constitutional-Evals/constitutions repository (revision `c34525f09629efe79d236837f89c022e64281363`, CC BY 4.0). Some of them derive from EigenBench (Chang et al., arXiv:2509.01938), as their provenance records.

The only modification is the recursive removal of embedded `scenario`/`scenarios` fields. Each file keeps its license, provenance and changelog.

## Out-of-sample constitutions

The 25 constitutions in `data/constitutions/ood-25/` restate published documents in our own words. The sources and the license of the adaptations are in `data/constitutions/ood-25/LICENSE`.

## Code adapted from the original Granite experiment

`src/constitution_metrics/protocol.py` and `src/constitution_metrics/metrics.py` copy, unchanged, the functions of the original Granite behavioral-distance code that this package uses: the prompt template, conditions, checkpoint, label probabilities, distances and CSV writers.

## Models and outputs

No model weights are included. The models used are named in `configs/models.json` with their exact revisions. Each comes with its own license and terms on its model card. Stored outputs (label probabilities and judge ratings) should be republished with the same credit and in line with those terms.

## Code license

The project owners have not yet chosen a license for the code. Until they do, this notice does not grant one. The CC BY 4.0 attributions above apply independently.
