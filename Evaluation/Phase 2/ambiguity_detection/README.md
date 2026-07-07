# Ambiguity Detection — Iteration 1 (ModernBERT on Kaggle)

Implements the training pipeline from [ambiguity_detection_plan.md](../ambiguity_detection_plan.md):
per-user-turn binary classification (*ambiguous* vs *not ambiguous*) with ModernBERT-base,
trained on free Kaggle GPUs, driven entirely from VS Code via the Kaggle CLI.

```
ambiguity_detection/
├── convert_data.py            # local: collapsed_datasets -> train/val/test JSONL
├── data/                      # converted data (uploaded to Kaggle as a private dataset)
│   ├── train.jsonl  val.jsonl  test.jsonl
│   ├── dialogues.jsonl        # §4.1 raw dialogue records (one per branch path)
│   ├── split_manifest.json    # story-id -> split (reproducibility, §7)
│   ├── stats.json             # counts, label balance, word-length percentiles
│   └── dataset-metadata.json  # Kaggle dataset descriptor
├── kaggle/
│   ├── ambiguity_modernbert_train.ipynb   # the Kaggle GPU notebook (§8)
│   └── kernel-metadata.json               # Kaggle kernel descriptor
├── push_to_kaggle.ps1         # one-command dataset + kernel push
└── results/                   # fetched Kaggle outputs land here (git-track results.{json,md})
```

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

## Data snapshot (converted 2026-07-06 from `outputs/collapsed_datasets/`)

- 97 source files (18 empty after Step-4 collapse) → **79 stories, 213 ambiguous relations**
- **558 deduped examples** (prior-turn negatives + ambiguous positives + 1 hard-negative
  reply per relation, with depth jitter): train 435 / val 86 / test 37
- Positive (ambiguous) rate ≈ **38%** in every split (story-level stratified split, seed 42)
- Longest example ≈ 570 words → `max_length` will land at 1024 tokens (audited in-notebook)
- Split sizes are uneven (val 86 vs test 37) because whole stories go to one split and
  stories vary in size — inherent to story-level splitting on 79 stories; fixed seed = 42

Re-run `python convert_data.py` whenever `outputs/collapsed_datasets/` grows (e.g. the
741-story run); then re-push the dataset with `.\push_to_kaggle.ps1 -Username <you>`.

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
   turn, no dialogue history) — the full-vs-ablation gap is the "context matters" evidence
6. Writes `results.json` / `results.md` and saves the best full-context model

## Known iteration-1 caveats

- **Small test split** (37 examples / 7 stories): metrics will have wide CIs — treat
  iteration 1 as a pipeline shakedown, not a headline number. Rerun after the 741-story batch.
- Labels inherit pipeline errors (see label-source caveat above).
- **Residual positional signal:** the turn-count probe (~0.55 macro-F1) is above the 0.39
  floor. It's modest and the model should beat it, but it's not zero — see the de-confounding
  section. The token-length story-proxy leakage is a small-sample artifact that clears at scale.
- `[CTX]` (story) is included in *both* the full and ablation inputs; the ablation isolates
  the value of **dialogue history**, not of the story itself.
- Licensing (§11): CoQA-derived text — keep the Kaggle dataset **private** until
  redistribution licensing is confirmed.
