# evaluation/phase2/

Does training on our generated dialogues help detect ambiguity in real conversations? A
ModernBERT classifier labels each user turn *ambiguous* or *not*. We train it on our synthetic
dialogues and, separately, on real Abg-CoQA dialogues, and test both on real Abg-CoQA.

## What is in this folder — and what is not

We ran 20 experiments. **All 20** are written up, with every result table, in
`docs/experiment_ledger.md`. **Only the code for Exp 16–20 is here**: the matched real-vs-synthetic
design (one dialogue per story, both sides matched), which is the result we present. Exp 1–15
have no code, data or notebook in this repo; their documents are in `exp1-15/`, and their data
and notebooks are on Kaggle.

No data is committed (it contains CoQA story text). The builders write it to `outputs/phase2/`
(gitignored); the training data used for each run is on Kaggle.

| File / folder | What it is |
|---|---|
| `README.md` | This file. |
| `code/` | `build_data/` — the 6 scripts that build Exp 16–20's data, and the test-story marks they read; `notebooks/` — the 2 Kaggle training notebooks. |
| `docs/` | How the evaluation works and what it found (reading order below), the full experiment ledger, and the design records. |
| `exp1-15/` | Documents from Exp 1–15, for anyone who wants the history. They describe code and a test set that are not in this repo. |

## Reading order

1. `docs/task_and_metrics.md` — what is measured: task, inputs, training sources, metrics, test sets.
2. `docs/data_construction.md` — how the data is built, with a worked example.
3. `docs/training_method.md` — how the model is trained, and how to run it on Kaggle.
4. `docs/results.md` — what the experiments found.
5. `docs/experiment_ledger.md` — every experiment in full, in order. It is our lab notebook,
   written as we went; you don't need it to follow the results.

Terms used across these docs (defined in full in `docs/task_and_metrics.md`):

| Term | Meaning |
|---|---|
| Pool A | The 82 Abg-CoQA test stories that have an ambiguous turn not about time. |
| Floor | The test set's share of ambiguous turns: the PR-AUC a constant guess gets. |
| Position probe | A baseline that sees only how deep in the dialogue a turn is (it counts turns). A model that doesn't beat it may just be counting turns. |
| `clr_ans` | The user's reply to a clarification question; labelled not ambiguous. |
| Max collapse | Test rows with the same story and question merged into one, labelled ambiguous if any copy was. |
| `DUP_SKIP` | 5 real training entries whose question repeats an earlier turn of their own dialogue; left out. |
| Scale | The first 100, 150, … 400 curated stories; 82–312 of them are used (`docs/data_construction.md`). |

## Exp 16–20

| Exp | Model input | Test set | Builders | Kaggle dataset | Kaggle notebook (version) |
|---|---|---|---|---|---|
| 16 | question only | 356, Abg-CoQA test pool A | — (see note) | `clarifigraph-qonly-matched-data` v1 | `clarifigraph-ambiguity-qonly-matched` v1 |
| 17 | question only | 522, pool A | `build_qonly_pools.py` + `build_qonly_test.py` | `clarifigraph-qonly-matched-data` v2 | `clarifigraph-ambiguity-qonly-matched` v2 |
| 18 | full dialogue | 645, pool A | `build_fullctx_pools.py` + `build_fullctx_test.py` | `clarifigraph-fullctx-matched-data` v1 | `clarifigraph-ambiguity-fullctx-matched` v1 |
| 19 | question only | 2095, all 500 test stories | `build_qonly_pools.py` + `build_qonly_test_all.py` | `clarifigraph-qonly-all-matched-data` | `clarifigraph-ambiguity-qonly-matched` v3 |
| 20 | full dialogue | 2674, all 500 test stories | `build_fullctx_pools.py` + `build_fullctx_test_all.py` | `clarifigraph-fullctx-all-matched-data` | `clarifigraph-ambiguity-fullctx-matched` v2 |

The notebooks' `kernel-metadata.json` point at the Exp 19 / 20 dataset names, under the
placeholder `<your-username>`: replace it with your Kaggle username before pushing
(`docs/training_method.md`, "Running on Kaggle").

**Exp 16 is not rebuilt by this code.** It was committed together with Exp 17, so the builders
are in their Exp 17 form. Exp 16 had the same training rows but a smaller test set (356 — without
the `clr_ans` reply turns Exp 17 added) and a validation set cut from the training dialogues. Use
its Kaggle dataset.

## What produces what

One line per step — `input ──[ what runs ]──► output`. All outputs land in `outputs/phase2/`.

```
1. coqa_abg_test.json                           ──[ LLM marking of the 107 test stories with an ambiguous turn ]───►  code/build_data/test_ids.txt   (82 ": no" = pool A)
2. coqa_abg_test.json + test_ids.txt            ──[ build_qonly_test.py / build_fullctx_test.py ]─────────────────►  pool A test sets: 522 / 645 turns   (Exp 17 / 18)
3. coqa_abg_test.json                           ──[ build_qonly_test_all.py / build_fullctx_test_all.py ]─────────►  all-stories test sets: 2095 / 2674 turns   (Exp 19 / 20)
4. coqa_abg_train.json + kept_ids.txt
   + pipeline outputs/collapsed_datasets/       ──[ build_qonly_pools.py / build_fullctx_pools.py ]───────────────►  real + synthetic training and validation pools
5. pools + one test set                         ──[ Kaggle notebook in code/notebooks/ ]──────────────────────────►  trained ModernBERTs + results   (written up in docs/experiment_ledger.md)
```

`test_ids.txt` (step 1) was marked by Claude Opus 5.5 and then checked by the authors.

## Rebuilding the data

Needs:

- `data/external/coqa_abg_train.json` and `coqa_abg_test.json` (see `data/external/README.md`)
- the pipeline's `outputs/collapsed_datasets/` and `outputs/stories/` (pool builders only;
  download the `outputs/` folder from Hugging Face, see `docs/overview.md`)
- `data/dataset-prep/non-temporal_curation/kept_ids.txt` (pool builders) and
  `code/build_data/test_ids.txt` (pool-A test builders)

```
python evaluation/phase2/code/build_data/build_qonly_pools.py      # then build_qonly_test.py or _test_all.py
python evaluation/phase2/code/build_data/build_fullctx_pools.py    # then build_fullctx_test.py or _test_all.py
```

Output goes to `outputs/phase2/data_qonly/` and `outputs/phase2/data_fullctx/`. To train, upload
that folder as a Kaggle dataset and push the matching notebook folder:
`kaggle kernels push -p evaluation/phase2/code/notebooks/qonly`.

The four test builders were re-run after the repo restructure; their output matches the data used
for Exp 17–20.

> **Caution — the id list grows.** The pool builders read *every* id in
> `data/dataset-prep/non-temporal_curation/kept_ids.txt`. Exp 16–20 used the
> 474 ids it holds today. When a new curation batch is combined, that file gets longer, and a
> rebuild will use more stories — it will **no longer reproduce Exp 16–20**. To reproduce them
> after that, use only the first 474 ids. Each pool build also writes the ids it used to
> `outputs/phase2/data_*/master_ids.txt`, so you can check.
