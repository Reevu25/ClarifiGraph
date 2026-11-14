# evaluation/phase2/exp1-15/

Documents from Exp 1–15, kept for anyone who wants the full history. **They describe code, data
and a test set that are not in this repo** (the Exp 1–15 recipe used `convert_data.py` and a
203-example test). The current setup, Exp 16–20, is documented in `../docs/` — start at
`../README.md`.

The three generations, for orientation:

| Exp | What changed | Test set |
|---|---|---|
| 1–7 | The training recipe: how synthetic dialogues become training rows (V1 jitter, V2 full priors, V3 matched-depth negatives), at a fixed 79 stories | 72 real examples |
| 8–15 | Scale: 100 → 400 stories, same recipe and test; Exp 15 matched synthetic to real by example count | 203 real examples, leakage-free |
| 16–20 | Matched real-vs-synthetic design, one dialogue per story — **the current setup** | 356 → 2674 examples, rebuilt |

| File | What it is |
|---|---|
| `README.md` | This file. |
| `iteration1_readme.md` | The original Phase 2 README from Exp 1–7: the first data recipe, the first real test set, the Kaggle workflow of that time, the first 2×2 results. |
| `data_walkthrough.md` | One knowledge-graph relation traced to the exact strings the model read, under the Exp 1–15 recipe (V1/V2/V3), plus the real-training and Exp 8–15 test sides. |
| `training_method.md` | The Exp 1–15 notebook's training method: loss, checkpoint choice, threshold tuning, baselines, per-seed reporting. |
| `scaling_curve.md` | Exp 8–15 results as one row per (scale, source, input), for plotting the scaling curve. |

Every Exp 1–15 result, with per-seed values, is in `../docs/experiment_ledger.md`.
