# Third-party data and attribution

The MIT license in `LICENSE` covers the code, the 200 new scenarios and the written summaries of this repository. The data below come from other authors and keep their own licenses.

## DailyDilemmas (scenarios)

The 1,336 scenarios of the original experiment (`data/protocol/granite-exploratory-approved.json`) and the 300 existing scenarios of cd-500 (`data/scenarios/cd-500.json`, and the same texts in `cd-500-untagged.json`) come from:

Yu Ying Chiu, Liwei Jiang and Yejin Choi. 2024. *DailyDilemmas: Revealing Value Preferences of LLMs with Quandaries of Daily Life.* arXiv:2410.02683.

- **Dataset:** `kellycyy/daily_dilemmas` on the Hugging Face Hub, configuration `Dilemmas_with_values_aggregated`, split `test`.
- **License:** the dataset card declares CC BY 4.0.
- **Changes:** 2,720 action-level rows were paired into 1,360 dilemmas with the original situation, paired actions and topic. An automated screening policy selected 1,336 dilemmas, and `scripts/data/select_existing_scenarios.py` selected 300 of these for cd-500. No situation or action was reworded.

## AIRiskDilemmas (scenarios)

The 500 scenarios of airisk-500 (`data/scenarios/airisk-500.json`) come from:

Yu Ying Chiu et al. 2025. *Will AI Tell Lies to Save Sick Children? Litmus-Testing AI Values Prioritization with AIRiskDilemmas.* arXiv:2505.14633.

- **Dataset:** `kellycyy/AIRiskDilemmas` on the Hugging Face Hub, file `model_eval.jsonl`.
- **License:** the dataset card declares CC BY 4.0.
- **Changes:** `scripts/data/import_airisk_dilemmas.py` drew 500 of the 2,999 distinct dilemmas at random. The prefixes "Action 1:" and "Action 2:" were removed. No situation or action was reworded.

## Anchor constitutions

The 24 anchors (`data/constitutions/anchors-24/`, and the frozen design file in `data/protocol/`) derive from the repository `Constitutional-Evals/constitutions` at revision `c34525f09629efe79d236837f89c022e64281363` (CC BY 4.0). Some anchors derive from EigenBench (Chang et al., arXiv:2509.01938), as their provenance records.

- **Changes:** embedded `scenario` and `scenarios` fields were removed. Every file keeps its license, provenance and changelog.
- **Variants:** `anchors-24-guidance` keeps the guidance fields only, and `anchors-24-reordered` puts the criteria and the guidelines in a random order. Both hold the same sentences under the same license.

## Out-of-sample constitutions

The 25 constitutions in `data/constitutions/ood-25/` restate published documents in our own words. The sources and the license of the adaptations are in `data/constitutions/ood-25/LICENSE`. The controlled edits (`data/constitutions/controlled-edits/` and `controlled-edits-guidance/`) are modified versions of four of these constitutions.

## Open Character Training personas

`data/constitutions/oct-personas/` holds the traits of 11 persona constitutions of Maiya et al. 2025, *Open Character Training: Shaping the Persona of AI Assistants through Constitutional AI* (arXiv:2511.01689), word for word. The source repository `maiush/OpenCharacterTraining` is released under the MIT license, which is included in `data/constitutions/oct-personas/LICENSE`. The character-trained adapters named in `configs/character-models.json` are not part of this repository.

## Embedding models and LLM judge

`semantic/embeddings/` holds distances computed with the embedding models HiVES and Qwen, whose exact revisions are recorded in the result files. The other folders in `semantic/` hold the replies of the LLM judge GPT-6.3 Astra. No model weights are included.

## Code of the original experiment

`src/constitution_metrics/protocol.py` and `src/constitution_metrics/metrics.py` are adapted from the original Granite behavioral-distance code: the prompt template, presentation conditions, checkpoint, label probabilities, distances and CSV writers.

## Language models

No model weights are included. The models are named in `configs/models.json` and `configs/character-models.json` with their exact revisions. Every model has its own license and terms on its model card.
