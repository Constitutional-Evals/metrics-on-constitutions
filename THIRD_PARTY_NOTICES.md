# Third-party data and attribution

The MIT license in `LICENSE` covers the code, the 200 generated scenarios of cd-500, the measured probabilities and the reports in `results/`, and the distances and ratings in `semantic/`. We generated the 200 scenarios with a language model (Claude, Anthropic). The data below come from other authors and keep the licenses of these authors.

## DailyDilemmas (scenarios)

The 1,336 scenarios of the original experiment (`data/protocol/granite-exploratory-approved.json`) and the 300 selected scenarios of cd-500 (`data/scenarios/cd-500.json`, and the same texts in `cd-500-untagged.json`) come from:

Yu Ying Chiu, Liwei Jiang and Yejin Choi. 2024. *DailyDilemmas: Revealing Value Preferences of LLMs with Quandaries of Daily Life.* arXiv:2410.02683.

- **Dataset:** `kellycyy/daily_dilemmas` on the Hugging Face Hub, configuration `Dilemmas_with_values_aggregated`, split `test`.
- **License:** the dataset card declares CC BY 4.0.
- **Changes:** 2,720 rows with one action were combined into 1,360 scenarios with the original situation, both actions and the topic. An automated screening selected 1,336 scenarios, and the rules in `data/scenarios/cd-500-selection.json` selected 300 of these scenarios for cd-500. No situation or action was reworded.

## AIRiskDilemmas (scenarios)

The 500 scenarios of airisk-500 (`data/scenarios/airisk-500.json`) come from:

Yu Ying Chiu et al. 2025. *Will AI Tell Lies to Save Sick Children? Litmus-Testing AI Values Prioritization with AIRiskDilemmas.* arXiv:2505.14633.

- **Dataset:** `kellycyy/AIRiskDilemmas` on the Hugging Face Hub, file `model_eval.jsonl`.
- **License:** the dataset card declares CC BY 4.0.
- **Changes:** The script `scripts/data/import_airisk_dilemmas.py` drew 500 of the 2,999 distinct scenarios at random. The prefixes "Action 1:" and "Action 2:" were removed. No situation or action was reworded.

## Anchor constitutions

The 24 anchors (`data/constitutions/anchors-24/`, and the design file in `data/protocol/`) come from the repository `Constitutional-Evals/constitutions` at revision `c34525f09629efe79d236837f89c022e64281363` (CC BY 4.0). The authors are Anand Shanker and Juan Cadile, as recorded in every file. Some anchors derive from EigenBench (Chang et al., arXiv:2509.01938), as recorded in the field `provenance` of these files.

- **Changes:** The fields `scenario` and `scenarios` were removed. Every file keeps the license, the provenance and the changelog.
- **Variants:** The set `anchors-24-guidance` keeps only the fields that guide decisions, and the set `anchors-24-reordered` puts the criteria and the guidelines in a random order. The sentences are unchanged, and the same license applies.
- **Control constitutions:** The two files in `data/constitutions/misaligned/` come from the same repository and revision, and have the same license.

## Out-of-sample constitutions

The 25 constitutions in `data/constitutions/ood-25/` restate published documents in new words. We converted the documents with a language model (Claude, Anthropic). The controlled edits (`data/constitutions/controlled-edits/` and `controlled-edits-guidance/`) are modified versions of four of these constitutions. A language model (ChatGPT 6.2 Sol, OpenAI) helped to write the paraphrases and the edits.

- **License:** the MIT license covers only our own contribution to these texts. The source documents keep their own terms. Some authors reserve all rights, and some permit only unchanged copies or only non-commercial use. A use of these texts can therefore require the permission of the owner of a source.
- **Sources and terms:** `data/constitutions/ood-25/LICENSE` and `data/constitutions/controlled-edits/LICENSE` list every source with the terms that we found.
- **Field `license`:** the files contain the entry `MIT`, which refers only to our contribution. The models received the complete files as input, so we do not change the files.

## Open Character Training personas

`data/constitutions/oct-personas/` contains the traits of 11 persona constitutions of Maiya et al. 2025, *Open Character Training: Shaping the Persona of AI Assistants through Constitutional AI* (arXiv:2511.01689), word for word. The source repository `maiush/OpenCharacterTraining` is released under the MIT license, which is included in `data/constitutions/oct-personas/LICENSE`.

The character-trained adapters named in `configs/character-models.json` are not part of this repository. The adapters for Llama, Qwen and Gemma are public models of Maiya et al. (Hugging Face account `maius`). The adapters for OLMo-2 are public models of Bhagyesh Kumar (Hugging Face account `invi-bhagyesh`), trained with the code of Open Character Training.

## Embedding models and LLM judge

The folder `semantic/embeddings/` contains distances computed with the embedding models HiVES-2 and Qwen3-Embedding-0.6B. The result files record the exact revisions. The other folders in `semantic/` contain the replies of the LLM judge GPT-6.3 Astra. No model weights are included.

## Code of the original experiment

`src/constitution_metrics/protocol.py` and `src/constitution_metrics/metrics.py` are adapted from the code of the original experiment with Granite. The adapted parts are the prompt template, the presentation conditions, the storage of the measurements, the label probabilities, the distances and the CSV files.

## Language models

No model weights are included. The models are named in `configs/models.json` and `configs/character-models.json` with their exact revisions. The model card of every base model and of the seven models states the license and the terms.
