# evaluation/phase2/docs/

How the Phase 2 evaluation works and what it found. Read in this order:

| # | File | What it is |
|---|---|---|
| 1 | `task_and_metrics.md` | What is measured: the classification task, the two input modes, the two training sources and how many dialogues each has, the metrics and baselines, and the test sets. |
| 2 | `data_construction.md` | How the Exp 16–20 training, validation and test data are built, with a worked example of real rows. |
| 3 | `training_method.md` | How the two notebooks train and evaluate, and how to run them on Kaggle. |
| 4 | `results.md` | How to read the numbers, then the Exp 17–20 results and what they mean. |
| 5 | `experiment_ledger.md` | All 20 experiments in order: goal, setup, full result tables, per-seed values, inference. |

Design records of the current setup (background for `data_construction.md`):

| File | What it is |
|---|---|
| `matched_setup.md` | Design spec of the matched setup (Exp 16, revised for Exp 17): every decision, the measurements behind it, and the checks run. |
| `fullctx_challenges.md` | Analysis written before Exp 18: what breaks when the input becomes the full dialogue, and the decisions that forced. |
| `README.md` | This file. |

Exp 1–15 documents are in `../exp1-15/`.
