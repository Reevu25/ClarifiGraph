# Training method (Exp 16–20)

How the two notebooks train and evaluate the classifier, and how to run them on Kaggle. Read from
the notebooks themselves: `../code/notebooks/qonly/train_qonly.ipynb` (question only, Exp 16/17/19)
and `../code/notebooks/fullctx/train_fullctx.ipynb` (full context, Exp 18/20). Apart from the input
field and the position-only probe, the two are identical.

## One notebook run = one experiment

One run trains **70 models**, one after another, and writes one results file:

- **7 scales**: 100, 150, 200, 250, 300, 350, 400 stories attempted (the first N ids of
  `kept_ids.txt`; 82–312 stories used, `data_construction.md`, "The story pool");
- **5 seeds**: 42, 43, 44, 45, 46;
- **2 sources**: real (Abg-CoQA) and syn (our synthetic dialogues).
 Loop order is seed first, then scale, then source — so at each seed the real and
synthetic models share the same validation stories and sit side by side.

```mermaid
flowchart TD
    IN["Inputs (one Kaggle dataset):<br/>training pools, validation pools,<br/>master_ids.txt, one test set"]
    LEN["Pick max length<br/>from token lengths"]
    SEED["For each seed<br/>42 … 46"]
    SCALE["For each scale<br/>100 … 400"]
    P["Story pool P for this scale"]
    SPLIT["Hold out 10% of P for validation<br/>(same stories for both sources)"]
    SRC["For each source<br/>real, syn"]
    TR["Training rows:<br/>one sampled dialogue per<br/>remaining story"]
    VA["Validation rows:<br/>validation pool,<br/>held-out stories only"]
    CHK{"Invariants hold?"}
    STOP["Stop the run"]
    TRAIN["Train a fresh ModernBERT<br/>(weighted loss, up to 5 epochs)"]
    CKPT["Keep the epoch with the<br/>best validation PR-AUC"]
    THR["Tune the threshold on validation,<br/>then freeze it"]
    TEST["Score the test set<br/>(full context: also the position probe)"]
    OUT["After all 70 models:<br/>mean, std, per-seed values → result files"]

    IN --> LEN --> SEED --> SCALE --> P --> SPLIT --> SRC
    SRC --> TR
    SRC --> VA
    TR --> CHK
    VA --> CHK
    CHK -->|no| STOP
    CHK -->|yes| TRAIN --> CKPT --> THR --> TEST
    TEST -.->|next source| SRC
    TEST -.->|next scale| SCALE
    TEST -.->|next seed| SEED
    TEST -->|all done| OUT
```

For every (seed, scale, source):

1. Take the story pool P for that scale (`data_construction.md`).
2. Hold out 10% of P's stories for validation, chosen by the seed — the same stories for both
   sources.
3. Training rows: one sampled dialogue per remaining story, from that source's pool, cut at the
   ambiguous question (earlier questions → 0, ambiguous question → 1; replies are not used).
   Validation rows: that source's validation pool, restricted to the held-out stories. These are
   built with the test's recipe, not cut from the training dialogues (`data_construction.md`,
   "Validation data").
4. Check the invariants, stopping the run if any fails: train positives = train stories; no story
   in both train and validation; validation not empty; no training input with two labels; the
   training set is majority-negative.
5. Train a fresh model, keep the best checkpoint, tune the threshold, score the test set (below).

## The model

| | Setting |
|---|---|
| Model | `answerdotai/ModernBERT-base`, two-class head, `sdpa` attention |
| Special tokens | `[CTX]` (story), `[USR]` (user turn), `[ASST]` (assistant turn), added to the tokenizer |
| Max length | Chosen per run: the smallest power of two ≥ the 99th percentile of the token lengths of the test rows and all training-pool rows (full context: 1024, nothing truncated) |
| Truncation | From the left, so the judged question at the end is never cut |
| Input field | `target_only_text` (question only) or `input_text` (full context) |

## Training

| | Setting |
|---|---|
| Loss | Cross-entropy with class weights `n / (2 × class count)` (explained below) |
| Optimiser | Learning rate 5e-5, 10% warmup steps, weight decay 0.01 |
| Batch | 8 per device × 2 gradient-accumulation steps = 16 per update (one GPU) |
| Epochs | At most 5, evaluated on validation after each one |
| Early stopping | Stop after 2 epochs without validation improvement |
| Checkpoint kept | The epoch with the best **validation PR-AUC** |
| Precision | fp16 on GPU |

**Class weights.** Training sets have more 0s than 1s (38–45% positive). Without weights, the
loss is dominated by the 0s and the model is pushed towards always answering "not ambiguous". Each
class `c` gets the weight

```
weight_c = n / (2 × n_c)        n = training rows, n_c = rows of class c, 2 = number of classes
```

Each row's loss is multiplied by its class's weight. Example: real at scale 400, seed 42, trains on 624
rows from 281 stories, so 281 positives and 343 negatives:

| Class | Rows | Weight | Total weight (rows × weight) |
|---|---|---|---|
| 1 | 281 | 624 / (2 × 281) = 1.11 | 312 |
| 0 | 343 | 624 / (2 × 343) = 0.91 | 312 |

Each class's total weight is always `n / 2`, so both classes count equally in the loss, whatever
their sizes. The weights are recomputed for every training set.

The checkpoint is chosen by PR-AUC because it judges ranking without any threshold: F1 at a fixed
0.5 cutoff would mix "ranks well" with "happens to be calibrated at 0.5".

## Evaluation

Three separate choices, made in this order and never mixed:

1. **Training** minimises the weighted loss on training rows.
2. **Checkpoint**: the epoch with the best validation PR-AUC.
3. **Threshold**: on validation, the cutoff that maximises positive-class F1. It is then frozen and
   applied to the test set. No test statistic — labels or base rate — is ever used to pick it.

Test metrics are PR-AUC (threshold-free), and positive-class precision, recall, F1 and macro-F1 at
the tuned threshold (also stored at 0.5). Definitions: `task_and_metrics.md`.

**Baselines.** The majority-class baseline is computed once per test set (always predict 0). The
full-context notebook also fits the **position-only probe** per run: logistic regression on the
`[USR]` and `[ASST]` counts, fitted on that run's training rows, threshold tuned on its validation
rows — the same treatment as the model.

## What a run writes

| File | Contents |
|---|---|
| `result_exp_<N>.json` | Settings, test-set counts, the majority baseline, and per configuration: mean, std and per-seed values of all 5 metrics, the tuned thresholds and (full context) the probe |
| `result_exp_<N>.md` | The same as a readable table |
| `result_exp_<N>_probs.json` | Every test example's predicted probability, for all 70 models — for later analysis only (paired tests, bootstrap intervals, re-scoring a subset of the test) |
| `result_exp_<N>_timing.csv` | Seconds per model |
| `length_histogram.png` | Token lengths and the chosen max length |

These files are not included in this repo. Every number from them is in `experiment_ledger.md`,
per-seed values in each experiment's toggle.

## Switching between experiments

Each notebook currently runs its **all-stories** experiment (Exp 19 / Exp 20). To run the pool-A
experiment (Exp 17 / Exp 18) instead, change two lines in the data cell:

| Notebook | Line | Exp 19 / 20 (as committed) | Exp 17 / 18 |
|---|---|---|---|
| question only | test file | `load_jsonl("qonly_test_all")` | `load_jsonl("qonly_test")` |
| question only | expected test size | `EXPECT_TEST = {"examples": 2095, "positives": 100}` | `{"examples": 522, "positives": 75}` |
| full context | test file | `load_jsonl("fullctx_test_all")` | `load_jsonl("fullctx_test")` |
| full context | expected test size | `EXPECT_TEST = {"examples": 2674, "positives": 105}` | `{"examples": 645, "positives": 78}` |

The output file names (`result_exp_<N>`) and the summary's experiment label are also hard-coded in
the last cells; change them to match. Exp 16 cannot be re-run from this code: its validation was cut from the training dialogues and its
test was smaller (`data_construction.md`, "Validation data").

## Running on Kaggle

The notebooks run on Kaggle's free GPUs. Each notebook folder holds the notebook and its
`kernel-metadata.json` (kernel id, T4 GPU, internet on, input dataset).

**One-time setup.**
1. `pip install kaggle`, then on kaggle.com → *Settings* → *API* → **Create New Token**. Put the
   downloaded `kaggle.json` in `%USERPROFILE%\.kaggle\` (or set `KAGGLE_USERNAME` / `KAGGLE_KEY`).
2. Phone-verify the Kaggle account — needed for GPU and internet in notebooks; without it the run
   cannot download ModernBERT.
3. Kaggle CLI 2.x accepts the username/key for reading but needs `KAGGLE_API_TOKEN` (your key) for
   creating datasets and pushing kernels: set `$env:KAGGLE_API_TOKEN = "<your key>"`.

**Build the data.** Download the `outputs/` folder from Hugging Face into the repo root (link:
`docs/overview.md`, "The final dataset"), then run the builders (`../README.md`, "Rebuilding the
data"). They write `outputs/phase2/data_qonly/` and `outputs/phase2/data_fullctx/`.

**Upload the data** as your own Kaggle dataset:

```powershell
kaggle datasets init -p outputs/phase2/data_qonly          # writes dataset-metadata.json; set its title and id
kaggle datasets create -p outputs/phase2/data_qonly        # first time
kaggle datasets version -p outputs/phase2/data_qonly -m "rebuild"   # later updates
```

**Point the notebook at your account.** In each notebook folder's `kernel-metadata.json`, the
kernel id (`id`) and the input dataset (`dataset_sources`) read `<your-username>/…`. Replace
`<your-username>` with your Kaggle username, and the dataset name with the one you created above.
Kaggle accepts a push only to your own account.

**Run and fetch:**

```powershell
kaggle kernels push -p evaluation/phase2/code/notebooks/qonly
kaggle kernels status <your-username>/<kernel-slug>      # until "complete"
kaggle kernels output <your-username>/<kernel-slug> -p outputs/phase2/results/
```

`kaggle kernels push` re-runs the whole notebook from the start. One run took 2.4–3.4 h (Exp 17: 2.37 h, 18: 2.66 h, 19: 3.10 h,
20: 3.40 h) against Kaggle's ~9 h limit and ~30 GPU-hours per week.

**Kaggle environment gotchas** — each one cost a failed run; don't undo them:
- **T4, not P100.** `kernel-metadata.json` sets `"machine_shape": "NvidiaTeslaT4"`. Kaggle's default
  P100 is not supported by its own preinstalled torch build (`CUDA error: no kernel image is
  available for execution on the device`).
- **One GPU only.** The notebook sets `CUDA_VISIBLE_DEVICES=0` before importing torch. The T4
  machine has two GPUs, and the trainer's automatic multi-GPU wrapper crashes ModernBERT.
- **Don't upgrade torch.** The first cell only upgrades `transformers` if it is older than 4.48, and
  never touches torch: a fresh torch wheel lacks kernels for Kaggle's GPUs. A check stops the run
  early with a clear message if torch can't use the GPU.
