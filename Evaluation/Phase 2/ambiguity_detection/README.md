# Ambiguity Detection — Iteration 1 (ModernBERT on Kaggle)

Implements the training pipeline from [ambiguity_detection_plan.md](../ambiguity_detection_plan.md):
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
  ModernBERT-base, ≤5 epochs × 2 models). One completed run ≈ 4 minutes on a single T4.
- `kaggle kernels push` re-runs the whole notebook from scratch each time (no incremental
  execution) — that's the intended loop: edit `.ipynb` locally in VS Code → push → fetch.
- The notebook auto-detects the attached dataset via `/kaggle/input/**/train.jsonl`
  (recursive), so it also runs locally (CPU or your own GPU) with `data/` next to it.

## What the notebook does (maps to plan sections)

1. **Token-length audit** (§5.2) → `max_length` = p99 rounded up to a power of two
2. `[CTX]/[USR]/[ASST]` registered as special tokens; **left-truncation** (§5, §5.1)
3. **ModernBERT-base**, `sdpa` attention, fp16, class-weighted cross-entropy,
   lr 5e-5, effective batch 32, ≤5 epochs, early stop on val macro-F1, seed 42 (§8, §6)
4. **Metrics** (§6): positive-class P/R/F1, macro-F1, PR-AUC, confusion matrix —
   at 0.5 **and** at the F1-optimal threshold tuned on val only
5. **Baselines** (§10): majority class + target-only ablation (`[CTX]` story + target
   turn, no dialogue history) — the full-vs-ablation gap tests whether dialogue context
   **transfers** to real data (on the real test it flipped — see Results)
6. Writes `results.json` / `results.md` and saves the full-context model checkpoint

## Results (real Abg-CoQA test — iteration 1)

Full numbers in [results/results.md](results/results.md); teammate-facing summary in
[RESULT_SUMMARY.md](RESULT_SUMMARY.md). Headline on the real, unseen test (PR-AUC, threshold-
independent; base rate / random = **0.29**):

| System | PR-AUC |
|---|---|
| Majority / random | 0.29 |
| Position-only probe | 0.34 |
| ModernBERT — full context | 0.40 |
| **ModernBERT — question-only (no history)** | **0.60** |

Three findings:
1. **Synthetic training transfers to real data** — both ModernBERT variants beat the majority
   floor and the position probe on real human labels over unseen stories (best ≈ 2× the base rate).
2. **Question-only transfers *better* than full-context (0.60 vs 0.40) — the reverse of the
   synthetic self-test** (where full-context hit ~0.90 val PR-AUC vs question-only 0.67). The
   full-context model over-fit to synthetic dialogue *structure*; the engineered prior-turn
   context is the least-transferable part. So the "context matters" hypothesis (§10) holds on
   synthetic data but **fails to transfer** — an actionable, honest result.
3. **De-confounding held on real data** — the position probe collapsed to the majority floor
   (PR-AUC 0.34 ≈ 0.29), confirming real ambiguity has no turn-count shortcut.

## Known iteration-1 caveats

- **Small real test** (72 examples / 28 stories, 21 positive): real human labels now, but the
  CIs are still wide — the 0.60-vs-0.40 gap is a strong *direction*, not a significance test.
  Raise `N_TEST_STORIES` toward the 53 disjoint stories, and grow the synthetic training pool.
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
