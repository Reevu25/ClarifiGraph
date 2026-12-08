# data/external/

Datasets from outside this project, used as they were released. Download them into this folder.
They are gitignored (we don't redistribute CoQA text); only this README, the `example_*` file and
its license are committed. No script in this repo makes or changes these files.

| File | Source | Used by |
|---|---|---|
| `README.md` | This file. | — |
| `coqa-train-v1.0.json` | CoQA training set v1.0, the official file unchanged (7,199 stories) — https://downloads.cs.stanford.edu/nlp/data/coqa/coqa-train-v1.0.json (CoQA site: https://stanfordnlp.github.io/coqa/) | Stage 2, Step 0: story text (`src/dialogue_generation/config.py` default `--coqa-path`) |
| `coqa_abg_train.json` | Abg-CoQA training set (6,468 entries, 628 stories with an ambiguous turn) — https://raw.githubusercontent.com/MeiqiGuo/AKBC2021-Abg-CoQA/main/abg-coqa/coqa_abg_train.json (repo: https://github.com/MeiqiGuo/AKBC2021-Abg-CoQA) | `data/dataset-prep/dataset-builder/build_ambiguous_stories.py`; `evaluation/phase2/code/build_data/build_*_pools.py` (real-data side) |
| `coqa_abg_test.json` | Abg-CoQA test set (1,055 entries, 500 stories, no overlap with the training stories) — https://raw.githubusercontent.com/MeiqiGuo/AKBC2021-Abg-CoQA/main/abg-coqa/coqa_abg_test.json | `evaluation/phase2/code/build_data/build_*_test*.py`, and the hand-marked `evaluation/phase2/code/build_data/test_ids.txt` |
| `LICENSE-Abg-CoQA` | Committed. Abg-CoQA's MIT License, copied unchanged; it covers `example_coqa_abg_train.json`. | — |
| `example_coqa_abg_train.json` | Committed. An excerpt of Abg-CoQA under its MIT License (see `LICENSE-Abg-CoQA`); the story text in it is from CoQA's Wikipedia domain (CC BY-SA 4.0). 2 entries of `coqa_abg_train.json` (one `ambiguous`, one `non_ambiguous`, same story) showing the file's shape: `{"version", "data": [{id, story, target_turn, history_turns, ambiguity, clarification_turn, source}]}`. | Reference only |
