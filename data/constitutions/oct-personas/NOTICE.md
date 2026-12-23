# Open Character Training personas (oct-personas)

These 11 constitutions hold the traits of the persona constitutions of Maiya et al., *Open Character Training: Shaping the Persona of AI Assistants through Constitutional AI* (arXiv:2511.01689), word for word. The source is the repository `maiush/OpenCharacterTraining` at revision `d1da9f03628cb4c5482ba2e494a7cba33bcd5818` (`constitutions/hand-written/`), released under the MIT license in `LICENSE`.

`scripts/data/import_oct_personas.py` builds the files. Each file has the same summary and overview sentence, and the example questions of the source are left out.

The set exists to compare the distance between two constitutions with the distance between two models that were trained on them (`character-report`, `configs/character-models.json`).
