# evaluation/phase2/

Does training on our generated dialogues help detect ambiguity in real conversations? A
ModernBERT classifier labels each user turn *ambiguous* or *not*. We train it on our synthetic
dialogues and, separately, on real Abg-CoQA dialogues, and test both on real Abg-CoQA.

## What is in this folder — and what is not

We ran 20 experiments. **All 20** are written up, with every result table, in
`docs/RESULTS_EXP.md`. **Only the code for Exp 16–20 is here**: the matched real-vs-synthetic
design (one dialogue per story, both sides matched), which is the result we present. Exp 1–15
have no code, data or notebook in this folder. Their code and data are in git history (the
`Evaluation` branch) and their data and notebooks on Kaggle.

No data is committed (it contains CoQA story text). The builders write it to `outputs/phase2/`
(gitignored); the training data used for each run is on Kaggle.

| File / folder | What it is |
|---|---|
| `README.md` | This file. |
| `code/` | `dataset_prep/` — the 6 scripts that build Exp 16–20's data; `notebooks/` — the 2 Kaggle training notebooks. |
| `docs/` | The experiment ledger, the Exp 16–20 design spec, the scaling table, the training method. |

## Exp 16–20

| Exp | Model input | Test set | Builders | Kaggle dataset | Kaggle notebook (version) |
|---|---|---|---|---|---|
| 16 | question only | 356, Abg-CoQA test pool A | — (see note) | `clarifigraph-qonly-matched-data` v1 | `clarifigraph-ambiguity-qonly-matched` v1 |
| 17 | question only | 522, pool A | `build_qonly_pools.py` + `build_qonly_test.py` | `clarifigraph-qonly-matched-data` v2 | `clarifigraph-ambiguity-qonly-matched` v2 |
| 18 | full dialogue | 645, pool A | `build_fullctx_pools.py` + `build_fullctx_test.py` | `clarifigraph-fullctx-matched-data` v1 | `clarifigraph-ambiguity-fullctx-matched` v1 |
| 19 | question only | 2095, all 500 test stories | `build_qonly_pools.py` + `build_qonly_test_all.py` | `clarifigraph-qonly-all-matched-data` | `clarifigraph-ambiguity-qonly-matched` v3 |
| 20 | full dialogue | 2674, all 500 test stories | `build_fullctx_pools.py` + `build_fullctx_test_all.py` | `clarifigraph-fullctx-all-matched-data` | `clarifigraph-ambiguity-fullctx-matched` v2 |

All Kaggle items are under the `gabbar365` account. The notebooks' `kernel-metadata.json` point
at the Exp 19 / 20 datasets.

**Exp 16 is not rebuilt by this code.** It was committed together with Exp 17, so the builders
are in their Exp 17 form. Exp 16 had the same training rows but a smaller test set (356 — without
the `clr_ans` reply turns Exp 17 added) and a validation set cut from the training dialogues. Use
its Kaggle dataset.

## Rebuilding the data

Needs:

- `data/external/coqa_abg_train.json` and `coqa_abg_test.json` (see `data/external/README.md`)
- the pipeline's `outputs/collapsed_datasets/` and `outputs/stories/` (pool builders only)
- the id lists in `data/dataset-prep/non-temporal_curation/`

```
python evaluation/phase2/code/dataset_prep/build_qonly_pools.py      # then build_qonly_test.py or _test_all.py
python evaluation/phase2/code/dataset_prep/build_fullctx_pools.py    # then build_fullctx_test.py or _test_all.py
```

Output goes to `outputs/phase2/data_qonly/` and `outputs/phase2/data_fullctx/`. To train, upload
that folder as a Kaggle dataset and push the matching notebook folder:
`kaggle kernels push -p evaluation/phase2/code/notebooks/qonly_matched`.

The four test builders were re-run after the repo restructure; their output matches the data used
for Exp 17–20.

> **Caution — the id list grows.** The pool builders read *every* id in
> `data/dataset-prep/non-temporal_curation/story_ids_batch_combined_no.txt`. Exp 16–20 used the
> 474 ids it holds today. When a new curation batch is combined, that file gets longer, and a
> rebuild will use more stories — it will **no longer reproduce Exp 16–20**. To reproduce them
> after that, use only the first 474 ids. Each pool build also writes the ids it used to
> `outputs/phase2/data_*/master_ids.txt`, so you can check.
