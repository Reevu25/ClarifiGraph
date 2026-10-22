# evaluation/phase2/code/

Code for Exp 16–20 only (see `../README.md`). The data builders find their files from their own
location and write to `outputs/phase2/` at the repo root.

| File / folder | What it is |
|---|---|
| `README.md` | This file. |
| `build_data/test_ids.txt` | Temporal marks on the 107 Abg-CoQA **test** stories that have an ambiguous turn: `<story_id> : yes` (25, temporal — dropped) or `: no` (82, kept = "pool A"). Read by the two pool-A test builders. |
| `build_data/build_qonly_pools.py` | Question-only training and validation pools, real and synthetic, matched one dialogue per story (Exp 16/17/19). |
| `build_data/build_qonly_test.py` | Question-only test set, pool A: 522 turns (Exp 17). |
| `build_data/build_qonly_test_all.py` | Question-only test set, all 500 Abg-CoQA test stories: 2095 turns (Exp 19). |
| `build_data/build_fullctx_pools.py` | Full-dialogue training and validation pools (Exp 18/20). |
| `build_data/build_fullctx_test.py` | Full-dialogue test set, pool A: 645 turns (Exp 18). |
| `build_data/build_fullctx_test_all.py` | Full-dialogue test set, all 500 test stories: 2674 turns (Exp 20). |
| `notebooks/qonly/` | Kaggle notebook `train_qonly.ipynb` + its `kernel-metadata.json` (Exp 16/17/19). |
| `notebooks/fullctx/` | Kaggle notebook `train_fullctx.ipynb` + its `kernel-metadata.json` (Exp 18/20). |

Each notebook folder is pushed as a unit: `kaggle kernels push -p <folder>` needs the notebook
next to its `kernel-metadata.json`.
