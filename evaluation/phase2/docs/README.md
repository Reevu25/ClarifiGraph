# Phase 2 docs

| File | What it is |
|---|---|
| `README.md` | This file. Below the line: the original Iteration-1 README (Exp 1–7). |
| `RESULTS_EXP.md` | The experiment ledger: all 20 experiments in order — goal, setup, result tables, per-seed values, inference. |
| `MATCHED_EVAL_SETUP.md` | Design spec of the matched real-vs-synthetic evaluation (Exp 16–20) — the code in `../code/` implements this. |
| `SCALING_CURVE.md` | One row per (scale, source, input) across the scaling experiments — the plottable companion to `RESULTS_EXP.md`. |
| `TRAINING_METHOD.md` | How the notebooks train: loss, checkpoint choice, threshold choice, what is reported. |
| `DATA_WALKTHROUGH.md` | One real KG relation traced end-to-end to the exact strings ModernBERT reads. |

---

> **Kept as written, for the record.** Everything below this line is the original Phase 2 README
> from Iteration 1 (Exp 1–7). The code, data and results folders it describes (`convert_data.py`,
> `build_abg_test.py`, `push_to_kaggle.ps1`, `data/`, `kaggle/`, `results/`) are **not in this
> repo any more** — see `../README.md` for what is, and where the rest lives.

# Ambiguity Detection — Iteration 1 (ModernBERT on Kaggle)

Implements the training pipeline from `ambiguity_detection_plan.md` (not in this repo):
per-user-turn binary classification (*ambiguous* vs *not ambiguous*) with ModernBERT-base,
trained on free Kaggle GPUs, driven entirely from VS Code via the Kaggle CLI.

**Train/val = synthetic pipeline data; test = real human-annotated Abg-CoQA** on unseen
stories — see [Real Abg-CoQA test set](#real-abg-coqa-test-set-what-the-headline-numbers-are-on).

```
ambiguity_detection/
├── convert_data.py            # local: collapsed_datasets -> synthetic train/val JSONL
├── build_abg_test.py          # local: coqa_abg_train.json -> real, filtered test.jsonl
├── data/                      # converted data (uploaded to Kaggle as a private dataset)
│   ├── train.jsonl  val.jsonl # SYNTHETIC (convert_data.py)
│   ├── test.jsonl             # REAL Abg-CoQA, unseen + quality-filtered (build_abg_test.py)
│   ├── dialogues.jsonl        # §4.1 raw dialogue records (one per branch path)
│   ├── split_manifest.json    # synthetic story-id -> split (reproducibility, §7)
│   ├── abg_test_manifest.json # real-test story IDs, filter/leakage counts, label balance
│   ├── stats.json             # counts, label balance, word-length percentiles
│   └── dataset-metadata.json  # Kaggle dataset descriptor
├── kaggle/
│   ├── ambiguity_modernbert_train.ipynb   # the Kaggle GPU notebook (§8)
│   └── kernel-metadata.json               # Kaggle kernel descriptor
├── push_to_kaggle.ps1         # one-command dataset + kernel push
└── results/                   # fetched Kaggle outputs land here (git-track results.{json,md})
```

## Real Abg-CoQA test set (what the headline numbers are on)

The synthetic split only measured agreement with our own pipeline. The real question is
whether training on synthetic data **transfers to real, human-annotated ambiguity detection** —
so the **test set is real Abg-CoQA** (`coqa_abg_train.json`), built by `build_abg_test.py`:

- **Story pool:** the `story_ids_batch_combined_no.txt` index (131 IDs; on this branch under
  `Evaluation/Phase 1/Labelling Setup/`, also on `KG_Gen`), restricted to stories **not** in
  the 79 synthetic training stories → **leakage-free**. First `N_TEST_STORIES=28` disjoint
  stories in file order (raise toward all 53 disjoint for more power).
- **Quality filter (whole entry dropped):** an `ambiguous` entry is excluded if its
  `clarification_turn.answers` has **<2 branches** (tagged ambiguous but no real choice) or
  **any "Unknown"** `org_ans`/`clr_ans` (degenerate answer). Non-ambiguous entries (empty
  clarification) are kept as negatives.
- **Result:** 28 stories → 82 raw → **72 kept** (dropped 6 single-branch + 4 Unknown) →
  **21 ambiguous / 51 non-ambiguous (~29%)**, all unseen, real labels. See `abg_test_manifest.json`.
- **Serialization is identical** to training (same `[CTX]/[USR]/[ASST]` template, reusing
  `convert_data.py`'s `serialize`): `[CTX] story` + history `[USR] q`/`[ASST] a` + the target
  `[USR] question` last (target answer excluded — we classify the question).
- **Caveat:** val is synthetic, test is real, so the val-tuned threshold may not transfer —
  lead with the **@0.5** numbers on the real test.

## Trajectory scope + positional de-confounding

The task is "as the dialogue builds toward the ambiguity, flag the turn where it appears" —
so each relation's trajectory runs from its prior turns to the ambiguous question, and we
emit one example per user turn (input truncated at that turn → the classified turn is always
last).

**The problem we found.** Emitting turns in this order naively lets the model cheat *without
reading the content*. The tempting worry is "the classified turn is always last, so the model
just learns last-turn = ambiguous" — but that's **not** the leak: every example (positive and
negative) ends at its target turn, so "is-last" is constant across both classes and can't
discriminate. The real leak is **conversation depth**: the ambiguous turn was always the
*deepest* turn in its trajectory, so before the fix a classifier that merely counts `[ASST]`
markers hit **~100% positive on the deepest bucket** — a pure turn-counting shortcut that
would collapse on real dialogues (Abg-CoQA test), where ambiguity occurs at any turn. Note
this is a *feature-level* correlation baked into how examples are built — dataloader shuffling
(on by default) cannot fix it; it has to be fixed at data-construction time.

**The fix.** Two seeded, reproducible knobs break the depth→label correlation while keeping
the required prior→ambiguous order (`relation_emissions` in `convert_data.py`):

1. **Prior-turn depth jitter** — keep a per-relation random `j ∈ [0, K]` of the prior pairs,
   so the ambiguous question lands at a *varied* depth instead of always at depth `K`.
2. **One depth-capped hard-negative reply** — append the clarification + one sampled branch
   reply (a genuinely *unambiguous* post-clarification turn) as a label-0 example, with its
   own independent jitter `jr ∈ [0, K-1]` so it lands at depth `≤ K` — never deeper than the
   deepest ambiguous turn. This keeps the deepest depth bucket **mixed** rather than
   pure-negative.

Result: every depth bucket contains both classes and no turn-count cleanly separates them.
The notebook's **position-only probe** measures the residual (see below).

## Label source (plan §4.2 placeholder — resolved)

Labels are **pipeline-derived**, not human-annotated:

| Turn | Label | Why |
|---|---|---|
| Prior-turn user questions (Step 2a) | 0 | generated from subject-neutral KG edges, judged unambiguous by the 3-layer preservation stack |
| Ambiguous opening question | 1 | always — every collapsed record is an ambiguity that survived Step 4 false-positive collapse |
| Sampled disambiguating reply | 0 | the clarification resolved it — a genuine, *hard* negative (except a reply that nests a further clarification → 1) |

Assistant turns are context-only (no label). Caveat for the dataset card: label quality is
bounded by pipeline precision (Step 4 collapse + the surplus-precision numbers from
Phase 1/LLM-as-Judge).

## Positional leakage — measured, not assumed

The notebook trains a logistic regression on **turn counts alone** (`[ASST]`/`[USR]` counts)
as a *positional-shortcut ceiling*. Depth→label after the fix (all splits):

| # assistant turns | % positive |
|---|---|
| 0 | 45% |
| 1 | 29% |
| 2 (deepest) | 40% |

No degenerate bucket (was **100%** at depth 2 pre-fix), and the deepest turn is *not*
always ambiguous. Turn-count-only macro-F1 ≈ **0.55** vs a majority floor ≈ 0.39 — a modest
residual the real ModernBERT model is expected to clear comfortably; that gap is the content
signal. Note: token *length* is deliberately **excluded** from the probe — length ≈ story
length, and the story is legitimate input the model *should* use; it proxies the label only
because there are just 79 stories here and washes out on the full 741-story run.

## Data snapshot

**Synthetic train/val** (`convert_data.py`, from `outputs/collapsed_datasets/`):
- 97 source files (18 empty after Step-4 collapse) → **79 stories, 213 ambiguous relations**
- **558 deduped examples** (prior-turn negatives + ambiguous positives + 1 hard-negative
  reply per relation, with depth jitter): **train 521 / val 37**, ~38% positive (story-level
  stratified, seed 42). No synthetic test split — the real Abg-CoQA set is the test.
- Longest example ≈ 570 words → `max_length` lands at 1024 tokens (audited in-notebook)

**Real test** (`build_abg_test.py`, from `coqa_abg_train.json`): **72 examples / 28 unseen
stories, 21 ambiguous / 51 non-ambiguous**, quality-filtered (see the section above).

Re-run `python convert_data.py` (synthetic) and/or `python build_abg_test.py` (real test)
whenever their sources change; then re-push with `.\push_to_kaggle.ps1 -Username <you>`.

## Record schema (identical across `train.jsonl` / `val.jsonl` / `test.jsonl`)

Every example, in all three splits, is one JSON line with the **same fields**:

| Field | Purpose |
|---|---|
| `input_text` | **Full** serialized dialogue: `[CTX] story` + all `[USR]/[ASST]` turns, target turn last |
| `target_only_text` | **Reduced** input: `[CTX] story` + the target turn only (no dialogue history) |
| `target_text` | The raw target question (the turn being classified) |
| `label` | `1` = ambiguous, `0` = not ambiguous |
| `dialogue_id`, `story_id`, `turn_index` | identifiers / metadata (not fed to the model) |

Because the schema is shared, the notebook trains **both ModernBERT variants on the same rows**,
differing only in which text column they read — that's what isolates the value of dialogue history:

| Model | Input column used |
|---|---|
| **ModernBERT — full context** | `input_text` (whole dialogue) |
| **ModernBERT — question-only (ablation)** | `target_only_text` (story + target turn) |
| Position-only probe | only `[ASST]`/`[USR]` **counts** parsed from `input_text` (no words) |
| Majority baseline | only `label` |

### What `val.jsonl` is for (it is never trained on)

`val` is a held-out **synthetic** slice used only to steer training, never for gradient updates.
It drives **two independent decisions** — note they use *different* metrics **on purpose**:

1. **Checkpoint selection — by val PR-AUC.** Every epoch (`eval_strategy="epoch"`) the notebook
   scores `val` and keeps the epoch with the best **PR-AUC** (`metric_for_best_model="pr_auc"`,
   `load_best_model_at_end`), early-stopping after 2 flat epochs. This picks *which model weights
   to keep*.
2. **Threshold tuning — by positive-class F1.** `tune_threshold` sweeps cutoffs on the kept
   model's `val` probabilities and takes the one that maximizes **positive-class F1**, then
   applies it to the real test (the `@tuned` rows). This picks *how to turn probabilities into
   yes/no*. Caveat: `val` is synthetic, `test` is real, so the cutoff may not transfer — hence
   we lead with `@0.5` and trust threshold-free PR-AUC most.

**Why two different metrics (and why it's not inconsistent).** These stages answer different
questions, and the choice of metric follows from that:

- *Selecting a model* compares **different models**. Doing it at a **fixed 0.5 cutoff** (as
  `macro_f1`/`f1` did) conflates ranking quality with whether the model happens to be calibrated
  at 0.5 — two models with identical ranking can score very different F1@0.5. **PR-AUC is
  threshold-free**, so it judges pure ranking quality; that's why we switched selection from
  macro-F1 to PR-AUC (git `7bef50c`).
- *Tuning a threshold* compares **cutoffs on one model**, so the metric **must** be
  threshold-*dependent* — PR-AUC is invariant to the threshold and literally can't be maximized
  over it. F1 is the natural threshold-dependent companion (a point on the PR curve), and we use
  the **positive-class** F1 (not macro) to keep the minority focus. So the earlier "macro-F1 is a
  poor, class-balanced, fixed-0.5 proxy" argument does **not** carry over to tuning — the
  fixed-0.5 distortion is exactly what tuning removes.

### `abg_test_manifest.json` — provenance of the real test set

Written by `build_abg_test.py`; documents exactly how `test.jsonl` was built (reproducibility + audit):

| Field | Meaning (current run) |
|---|---|
| `source` | `coqa_abg_train.json` (real human-annotated Abg-CoQA) |
| `filter_index` | `story_ids_batch_combined_no.txt`, restricted to stories **not** in training |
| `n_test_stories_requested` | 28 (`N_TEST_STORIES`) |
| `selected_story_ids` | the 28 disjoint stories chosen (in index order) |
| `stories_with_examples` | 26 — **2 of the 28 kept zero examples** (all their turns were filtered out) |
| `raw_entries` → `kept` | 82 → **72** after filtering |
| `dropped_total` / `dropped_by_reason` | 10 = **6 single_branch + 4 unknown_answer** |
| `positives` / `negatives` / `positive_rate` | 21 / 51 / **0.29** |
| `leakage_overlap_with_training` | **0** (asserted disjoint from the 79 training stories) |
| `quality_filter` | the rule applied: drop ambiguous entry if <2 branches or any "Unknown" answer |

## Workflow: VS Code → Kaggle GPU

### One-time setup
1. `pip install kaggle`
2. kaggle.com → *Settings* → *API* → **Create New Token** (downloads a `kaggle.json`
   with your `username` + `key`). Then **either**:
   - **`.env` (recommended, keeps it in this folder):** `cp .env.example .env` and paste
     `KAGGLE_USERNAME` / `KAGGLE_KEY` into it. `push_to_kaggle.ps1` loads this `.env`
     into the environment before calling the CLI. `.env` is **gitignored** (repo-root
     `.gitignore`) so the token is never committed. The script also checks a repo-root
     `.env`, or pass `-EnvFile <path>`.
   - **Global:** drop `kaggle.json` at `%USERPROFILE%\.kaggle\kaggle.json` (the CLI default).
3. **Phone-verify** the Kaggle account (Settings) — required for GPU + internet access
   in notebooks. Without it the kernel run fails to download ModernBERT from HF.

> Why `.env` works: the Kaggle CLI authenticates from these env vars (no `kaggle.json`
> required). The CLI doesn't read `.env` files itself — the push script loads it for you.
>
> **CLI 2.x auth note (important):** the installed CLI is the new **Kaggle CLI 2.2.3**,
> which accepts `KAGGLE_USERNAME`/`KAGGLE_KEY` for *reads* but needs `KAGGLE_API_TOKEN`
> for *writes* (dataset create / kernel push). The classic key value works as that token —
> `push_to_kaggle.ps1` sets `KAGGLE_API_TOKEN = KAGGLE_KEY` automatically. If you run the
> raw CLI by hand, `export KAGGLE_API_TOKEN=<your key>` first.

### Run
```powershell
cd "Evaluation/Phase 2/ambiguity_detection"
python convert_data.py                      # (re)build data/
.\push_to_kaggle.ps1                         # username+key from .env; push & start GPU kernel
# or: .\push_to_kaggle.ps1 -Username <you>   # override the .env username
```

### Monitor & fetch results
The live slug follows the notebook **title**, so it is
`clarifigraph-ambiguity-**detection**-modernbert` (URL:
https://www.kaggle.com/code/gabbar365/clarifigraph-ambiguity-detection-modernbert):
```powershell
$env:KAGGLE_API_TOKEN = $env:KAGGLE_KEY   # if running the CLI directly
kaggle kernels status gabbar365/clarifigraph-ambiguity-detection-modernbert   # poll until "complete"
kaggle kernels output gabbar365/clarifigraph-ambiguity-detection-modernbert -p results
```

Outputs: `results.json` (all metrics), `results.md` (headline table), `length_histogram.png`,
and `model_full_context/` (fine-tuned checkpoint + tokenizer).

### Kaggle environment gotchas (each cost a failed run — do not undo these)
- **Force T4, not P100.** `kernel-metadata.json` sets `"machine_shape": "NvidiaTeslaT4"`.
  Kaggle's default (`"Gpu"`) assigns a **P100 (sm_60)**, but Kaggle's preinstalled
  **torch 2.10+cu128 dropped Pascal** (supports only sm_70–sm_120) → `CUDA error: no
  kernel image is available for execution on the device`. T4 is sm_75, which torch supports.
  (Valid `machine_shape` values: `NvidiaTeslaT4`, `NvidiaTeslaP100`, `Tpu1VmV38`.)
- **Single-GPU pin.** The notebook sets `CUDA_VISIBLE_DEVICES=0` *before* `import torch`.
  The T4 accelerator is **T4 ×2**, and HF Trainer auto-wraps the model in `nn.DataParallel`,
  which **crashes ModernBERT** (`StopIteration` in `self.dtype` on the replica GPU). One T4
  is ample for this data size.
- **Do NOT `-U` upgrade torch** in the notebook — pulling a fresh PyPI wheel re-triggers the
  GPU-arch mismatch. The install cell only bumps `transformers` if it is older than 4.48
  (Kaggle already ships 5.x), leaving Kaggle's GPU-matched torch untouched. A pre-flight
  guard raises a clear error if torch lacks kernels for the assigned GPU.
- **Auth:** the CLI 2.2.x needs `KAGGLE_API_TOKEN` (= your classic key) for writes; the push
  script sets it from `KAGGLE_KEY`. See the auth note above.

### Notes / limits
- Kaggle GPU quota ≈ 30 h/week; a full run takes **well under 1 GPU-hour** (~1k examples,
  ModernBERT-base, ≤5 epochs × 4 models). One completed run ≈ 5–8 minutes on a single T4.
- `kaggle kernels push` re-runs the whole notebook from scratch each time (no incremental
  execution) — that's the intended loop: edit `.ipynb` locally in VS Code → push → fetch.
- The notebook auto-detects the attached dataset via `/kaggle/input/**/train.jsonl`
  (recursive), so it also runs locally (CPU or your own GPU) with `data/` next to it.

## What the notebook does (maps to plan sections)

1. **Token-length audit** (§5.2) → `max_length` = p99 rounded up to a power of two
2. `[CTX]/[USR]/[ASST]` registered as special tokens; **left-truncation** (§5, §5.1)
3. **ModernBERT-base**, `sdpa` attention, fp16, class-weighted cross-entropy,
   lr 5e-5, effective batch 32, ≤5 epochs, **best checkpoint by val PR-AUC**, seed 42 (§8, §6)
4. **Metrics** (§6): positive-class P/R/F1, macro-F1, PR-AUC, confusion matrix —
   at 0.5 **and** at the F1-optimal threshold tuned on val only
5. **2×2 models + baselines** (§10): {synthetic, real-Abg-CoQA} training × {full-context,
   question-only} input, plus majority + position-only probe — the full-vs-question-only gap
   isolates whether dialogue history helps (on real data it doesn't — see Results)
6. Writes `results.json` / `results.md` (incl. the PR-AUC scoreboard) and the model checkpoint

## Results — 2×2 comparison, multi-seed (real Abg-CoQA test)

Full numbers in `results_exp/result_exp_7.md` and the teammate summary `RESULT_SUMMARY.md` (both
in git history, not in this repo); the same numbers are in `RESULTS_EXP.md`. Four ModernBERTs — **{synthetic, real Abg-CoQA} training ×
{full-context, question-only} input** — each trained over **3 seeds**, all on the **same**
72-example real test. PR-AUC, **mean ± std** (base rate / random = **0.29**):

| Trained on ↓ / Input → | Full context | Question-only |
|---|---|---|
| **Synthetic** | 0.37 ± 0.03 | **0.54 ± 0.07** |
| **Real Abg-CoQA** | 0.34 ± 0.06 | 0.46 ± 0.08 |

Baselines: majority 0.29 · position-probe 0.34.

Findings (read the ± bands — overlapping ⇒ within noise):
1. **Our synthetic training matches (slightly beats) real training.** Synthetic mean ≥ real mean
   in every cell; bands overlap ⇒ "at least a tie, trending synthetic-better." Our scalable data
   is **not worse** than the real human dataset. *(A single earlier run said "real beats
   synthetic" — multi-seed averaging showed that was noise.)*
2. **Dialogue history does not help — it hurts.** Question-only > full-context in both regimes;
   the synthetic bands don't overlap (0.54 vs 0.37). The "context matters" hypothesis (§10) fails.
3. **Question-only beats the baselines** (0.54 ≫ position 0.34); full-context (~0.35) barely does.
4. **De-confounding held** — the position probe sits near the floor on the real test.

Caveat: bands are wide (72 test turns, ±0.03–0.08 from GPU/seed noise) — "synthetic > real" is a
trend, not proven. Bigger real test + more seeds would tighten it.

## Known iteration-1 caveats

- **Small-sample noise dominates the magnitudes.** 72 test / tiny vals (synthetic 37, real 23).
  Retraining the *same* model (same data, seed, recipe, `max_length`) shifts PR-AUC by
  **±0.03–0.08** (GPU non-determinism). We now train **3 seeds per config and report mean ± std**;
  a single earlier run had flipped the synthetic-vs-real verdict. Trustworthy *patterns*:
  question-only > full; synthetic ≥ real; question-only > baselines. Further tightening: bigger
  real test (`N_TEST_STORIES` → 53), more seeds, and/or deterministic training.
- **Both models over-fire "ambiguous"** at 0.5 (class weights set for the synthetic ~38%
  positive rate vs the real ~29%, plus domain shift) — so lead with threshold-independent
  PR-AUC, not accuracy/F1 at 0.5.
- **Training** labels inherit synthetic-pipeline errors; the **test** labels are human (real
  Abg-CoQA), so test error is honest even if training data is imperfect.
- **Story-text overlap is avoided by design** — the 28 test stories are disjoint from the 79
  training stories, so the transfer claim is clean (not memorization).
- **Positional probe:** on the *synthetic train/val* it reaches ~0.55 macro-F1 (a modest
  residual of the depth confound — see the de-confounding section); on the *real test* it drops
  to the majority floor, so no positional shortcut survives on real data.
- `[CTX]` (story) is included in *both* the full and ablation inputs; the ablation isolates
  the value of **dialogue history**, not of the story itself.
- Licensing (§11): CoQA-derived text — keep the Kaggle dataset **private** until
  redistribution licensing is confirmed.
