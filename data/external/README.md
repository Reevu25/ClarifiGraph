# data/external/

Datasets from outside this project. Download them into this folder. They are gitignored (we
don't redistribute CoQA text); only this README and the `example_*` file are committed.

| File | Source | Used by |
|---|---|---|
| `README.md` | This file. | — |
| `coqa-train-v1.0.json` | CoQA training set v1.0 — https://stanfordnlp.github.io/coqa/ | Stage 2, Step 0: story text (`src/dialogue_generation/config.py` default `--coqa-path`) |
| `coqa_abg_train.json` | Abg-CoQA training set — https://github.com/MeiqiGuo/AKBC2021-Abg-CoQA | `data/dataset-prep/dataset-builder/build_ambiguous_stories.py`; `evaluation/phase2/code/build_data/build_*_pools.py` (real-data arm) |
| `coqa_abg_test.json` | Abg-CoQA test set — same source | `evaluation/phase2/code/build_data/build_*_test*.py` |
| `example_coqa_abg_train.json` | Committed. 2 entries of `coqa_abg_train.json` (one `ambiguous`, one `non_ambiguous`, same story) showing the file's shape: `{"version", "data": [{id, story, target_turn, history_turns, ambiguity, clarification_turn, source}]}`. | Reference only |
