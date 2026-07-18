# Ambiguity Detection in Multi-Turn Dialogue — Planning Report (Iteration 1)

**Task:** Per-user-turn binary classification of *ambiguous* vs *not ambiguous*, conditioned on prior dialogue context.
**Model:** ModernBERT (encoder-only, 8,192-token context).
**Target environment:** Free Kaggle GPUs (T4×2 or P100, 16 GB).
**Status:** Foundation setup. Data-conversion sections are left as marked placeholders.

---

## 1. Objective

Train a lightweight encoder classifier that, given a dialogue's context and the latest user turn, predicts whether that user turn is **ambiguous** (needs clarification) or **not ambiguous** (can be acted on directly). This is a discriminative task — no text generation — which is why an encoder-only model is the right, cheap tool.

Success for iteration 1 is a **working end-to-end pipeline**: raw dialogues → per-turn examples → fine-tuned ModernBERT → evaluated on a held-out split, with reproducible metrics.

---

## 2. Task formulation

- **Unit of prediction:** a single user turn.
- **Label space:** binary — `1 = ambiguous`, `0 = not ambiguous`.
- **Conditioning:** the story/system context + all prior turns (user *and* assistant) up to and including the target turn.
- **Expansion rule:** one dialogue with *N* user turns produces *N* training examples, one per user turn, each with progressively longer context. Assistant turns are never labeled; they only ever appear as context.

**Why assistant turns must be in the context:** ambiguity is context-dependent. "NYC to London, next Friday" is underspecified in isolation but *unambiguous* if the assistant just asked "from where, and when?". Stripping assistant turns would corrupt the labels.

---

## 3. Model choice

### Decision: ModernBERT-base (primary)

| Property | Value / Rationale |
|---|---|
| Architecture | Encoder-only, BERT-style, bidirectional |
| Context window | **8,192 tokens** — the effective maximum for any open-source encoder today |
| Key features | RoPE positional embeddings, local–global alternating attention, unpadding, GeGLU |
| Params | base ≈ 150M (start here) / large ≈ 400M (fallback if base underperforms) |
| Availability | Free, open-source, hosted on Kaggle and HuggingFace Hub |
| Speed | Up to 2–4× faster than DeBERTa on comparable inputs |

**Why not a bigger-context encoder:** none exists as a mature open option. Encoders have converged at 8,192 (ModernBERT, mmBERT, EuroBERT); NeoBERT is 4,096. Larger windows only exist on decoder-only LLMs (128k+), which are heavier and worse per-dollar for pure classification. 8,192 is the ceiling and it is plenty, because the ambiguity signal sits in the most recent turns.

**Escalation path if base isn't enough:** ModernBERT-large (same 8,192 window, more capacity) before considering anything more exotic.

### Attention-implementation note (Kaggle-specific)
ModernBERT recommends Flash Attention 2 for speed, but FA2 needs Ampere-or-newer GPUs. Kaggle's **T4 (Turing) and P100 (Pascal) do not fully support FA2** — run with the default `sdpa` attention implementation instead. It works fine, just somewhat slower.

---

## 4. Data schema

### 4.1 Raw storage (one record per dialogue)

Only user turns carry a `label`. Assistant turns are context-only.

```json
{
  "dialogue_id": "d_001",
  "context": "Story / system context that sets the scene.",
  "turns": [
    { "role": "user",      "text": "Book me a flight.",           "label": 1 },
    { "role": "assistant", "text": "Sure — from where, and when?"             },
    { "role": "user",      "text": "NYC to London, next Friday.", "label": 0 },
    { "role": "assistant", "text": "Here are the options..."                  }
  ]
}
```

### 4.2 Expanded examples (one record per user turn — model-ready)

The dialogue above yields **two** examples:

```json
{ "dialogue_id": "d_001", "turn_index": 0, "label": 1,
  "input_text": "[CTX] Story... [USR] Book me a flight." }

{ "dialogue_id": "d_001", "turn_index": 2, "label": 0,
  "input_text": "[CTX] Story... [USR] Book me a flight. [ASST] Sure — from where, and when? [USR] NYC to London, next Friday." }
```

> **[PLACEHOLDER — DATA CONVERSION]**
> The script that walks each raw dialogue, emits one example per user turn, applies the serialization template (§5), and writes a train/val/test JSONL is **to be implemented**. Inputs: raw dialogue files in the schema of §4.1. Outputs: `{train,val,test}.jsonl` with fields `dialogue_id`, `turn_index`, `input_text`, `label`. See §7 for the split rule this script must respect.

> **[PLACEHOLDER — LABEL SOURCE]**
> Document where the `label` per user turn comes from (human annotation guidelines, annotator agreement, or heuristic/LLM-assisted labeling). This determines dataset quality and is required for the eventual dataset card.

---

## 5. Serialization format

A single template, used **identically at training and inference**.

```
[CTX] {context}
[USR] {user_turn_1}
[ASST] {assistant_turn_1}
[USR] {user_turn_2}
...
[USR] {target_user_turn}      <-- always last; this is what is classified
```

Rules:
- **Role markers** `[CTX]`, `[USR]`, `[ASST]` are added as literal strings. Register them as **special tokens** in the tokenizer so they are never sub-word-split.
- The **target user turn is always last**, so its position implicitly marks it as the item under classification. No separate target flag is needed for v1.
- **Classification head:** pool the `[CLS]` (first) token representation → linear → 2 logits (or 1 logit + sigmoid). `[CLS]` pooling is the v1 default; pooling over just the target-turn tokens is a later refinement.

### 5.1 Truncation strategy — **left-truncate**

When a serialized example exceeds `max_length`, drop the **oldest** turns first. Always preserve:
1. the target user turn (the last `[USR]` block), and
2. the `[CTX]` marker (context may itself be truncated if needed, but keep its presence).

Never right-truncate — that would cut the very turn being classified. This is safe because the ambiguity signal concentrates in the recent turns.

### 5.2 `max_length` tuning (compute matters)

Attention cost scales ~quadratically: going 512 → 8,192 tokens is 16× the input but ~256× the compute, and materially longer wall-clock. **Do not default to 8,192.** Instead:
- Compute the token-length distribution of your expanded examples.
- Set `max_length` to roughly the **95th–99th percentile** length, rounded to a convenient value (e.g. 1,024 / 2,048 / 4,096).
- Only the small tail gets left-truncated. This can cut training time by an order of magnitude with negligible accuracy loss.

> **[PLACEHOLDER — LENGTH AUDIT]**
> Add the length-distribution histogram + chosen `max_length` once real converted data exists.

---

## 6. Class imbalance & metrics

Ambiguous turns are likely the minority (or majority — measure it). **Accuracy is misleading under imbalance; do not lead with it.**

Primary metrics (report all):
- **Precision, Recall, F1 on the positive (ambiguous) class** — the headline numbers.
- **Macro-F1** across both classes.
- **PR-AUC** (precision-recall AUC) for the positive class — threshold-independent.
- **Confusion matrix.**

Handling imbalance during training (pick one, compare):
- Class-weighted cross-entropy (weight ∝ inverse class frequency), or
- Oversampling the minority class in the dataloader.

**Threshold tuning:** the model outputs a probability; the 0.5 cutoff is arbitrary. Tune the decision threshold **on the validation set** according to which error is worse — over-asking (false positives → annoying) vs under-asking (false negatives → wrong actions on ambiguous input). Report metrics at the tuned threshold *and* at 0.5.

---

## 7. Data splitting — **split by dialogue, not by turn**

**Critical to avoid leakage.** All turn-examples from a single dialogue share overlapping contexts (turn 3's input contains turn 1's input). If turns from the same dialogue land in both train and test, the model effectively sees near-duplicate contexts at test time and metrics are inflated.

Rule: assign **whole dialogues** to train / val / test. Every example from `d_001` goes entirely to one split.

- Suggested ratio: 80 / 10 / 10 by dialogue.
- **Stratify** the dialogue-level split so the positive-class rate is similar across splits.
- Fix a random seed and record it.

> **[PLACEHOLDER — SPLIT MANIFEST]**
> Save the list of `dialogue_id`s per split alongside the data so results are reproducible and future iterations reuse the same test set.

---

## 8. Training setup (Kaggle)

Framework: HuggingFace `transformers` + `Trainer` (or `datasets` + a short PyTorch loop). Full fine-tuning is fine at this model size — no LoRA needed.

Starting hyperparameters (tune on val):

| Hyperparameter | Starting value |
|---|---|
| Learning rate | 5e-5 (ModernBERT tolerates 5e-5–1e-4) |
| Batch size | 16 (use gradient accumulation if OOM) |
| Epochs | 3 (early-stop on val macro-F1) |
| Warmup ratio | 0.1 |
| Weight decay | 0.01 |
| `max_length` | from §5.2 percentile audit |
| Attention impl. | `sdpa` (FA2 unsupported on T4/P100) |
| Mixed precision | `fp16` (or `bf16` if supported) |
| Seed | fixed, recorded |

Practical notes:
- Kaggle free quota (~30 hr/week) is ample for a few epochs over tens of thousands of examples.
- Save the best checkpoint by **val macro-F1** (or positive-class F1), not by loss.
- Log everything needed to reproduce: config, seed, split manifest, library versions.

> **[PLACEHOLDER — TRAINING NOTEBOOK]**
> The Kaggle notebook (load model → tokenize with special tokens → weighted loss → train → eval) is to be implemented once converted data exists.

---

## 9. Inference / live use

At serving time, replicate §5 exactly:
1. Build the string: `[CTX] context` + all turns so far + the incoming `[USR] target_user_turn`.
2. Left-truncate to `max_length` (same rule).
3. One forward pass → probability → threshold → label.
4. If the assistant then replies, append that `[ASST]` turn to the buffer; it becomes context for classifying the *next* user turn.

So live use is just this classifier called once per incoming user message against a growing context buffer.

---

## 10. Baselines & ablations (lightweight for iteration 1)

Even in a first pass, include cheap reference points so the ModernBERT number means something:
- **Majority-class baseline** (predict the more common label always) — the floor.
- **Context ablation:** train one variant on the *target turn only* (no prior turns). If ModernBERT-with-context beats target-only, you've empirically shown context matters — a clean, publishable result.

(DeBERTa-v3 / RoBERTa comparisons are deferred — they'd force 512-token truncation, so they're not apples-to-apples here. Skip for iteration 1.)

---

## 11. Publishing (defer to after a working pipeline)

Iteration 1 goal is the pipeline, not the paper. Once metrics are solid, the community contributions in priority order:
1. **The labeled dataset** — per-user-turn ambiguity labels in multi-turn dialogues, on HuggingFace Hub with a dataset card, datasheet, license, and the split manifest. This is the real gap: existing benchmarks (CLAMBER, ClariQ, Abg-CoQA, ClarifyMT-Bench) mostly target single-query ambiguity or LLM behavior, not per-turn context-dependent labels with a small encoder.
2. **The fine-tuned ModernBERT model** + model card + reproducible eval.
3. **The training/eval code** for reproducibility.

> **[PLACEHOLDER — LICENSING]**
> Confirm the source dialogues can be redistributed and under what license before any public dataset release.

---

## 12. Known pitfalls (checklist)

- [ ] Split by **dialogue**, never by turn (§7).
- [ ] Register role markers as **special tokens** (§5).
- [ ] **Left-**truncate, preserving the target turn (§5.1).
- [ ] Don't default `max_length` to 8,192 — use the percentile audit (§5.2).
- [ ] Lead with **F1 / PR-AUC**, not accuracy (§6).
- [ ] Keep the serialization **identical** at train and inference (§5, §9).
- [ ] Use `sdpa` attention on Kaggle, not FA2 (§3).
- [ ] Record seed + split manifest + config for reproducibility.

---

## 13. Open placeholders summary

| Section | Placeholder | Needed before | Status (2026-07-06) |
|---|---|---|---|
| §4.2 | Data-conversion script (raw → expanded JSONL) | Training | ✅ [ambiguity_detection/convert_data.py](ambiguity_detection/convert_data.py) |
| §4.2 | Label-source documentation | Dataset release | ✅ pipeline-derived labels, documented in [ambiguity_detection/README.md](ambiguity_detection/README.md) |
| §5.2 | Token-length audit → `max_length` | Training | ✅ computed in-notebook (p99 → power of two; data max ≈600 words → 1024) |
| §7 | Split manifest (dialogue IDs per split) | Training | ✅ `ambiguity_detection/data/split_manifest.json` (story-level, stratified, seed 42) |
| §8 | Kaggle training notebook | Training | ✅ [ambiguity_detection/kaggle/ambiguity_modernbert_train.ipynb](ambiguity_detection/kaggle/ambiguity_modernbert_train.ipynb) |
| §11 | Licensing confirmation | Public release | ⏳ open — CoQA-derived; Kaggle dataset kept private |

---

## 14. Implementation (Iteration 1) — 2026-07-06

Everything lives in [ambiguity_detection/](ambiguity_detection/); see its README for the
VS Code → Kaggle CLI workflow (`convert_data.py` → `push_to_kaggle.ps1` → `kaggle kernels output`).

- **Source data**: `outputs/collapsed_datasets/` (97 files, 18 empty) → 79 stories,
  213 ambiguous relations → **558 per-user-turn examples** (train 435 / val 86 / test 37),
  ~38% positive in every split.
- **Trajectory scope**: per-user-turn examples building up to the ambiguous question, plus
  one depth-capped hard-negative reply per relation.
- **Labels**: prior-turn user questions = 0, ambiguous opening question = 1 (always),
  sampled disambiguating reply = 0.
- **Positional de-confounding**: the ambiguous turn was always the deepest, making
  turn-count a giveaway (100% positive at the deepest bucket). Fixed with (1) prior-turn
  depth jitter and (2) a depth-capped hard-negative reply, so every depth bucket is mixed.
  A turn-count-only **leakage probe** in the notebook measures the residual (~0.55 macro-F1
  vs 0.39 floor — modest; the real model must beat it). Length is excluded from the probe
  (story-length proxy, legitimate signal, washes out at scale).
- **Notebook** covers: length audit, special tokens + left truncation, class-weighted
  ModernBERT-base fine-tune (`sdpa`, fp16), P/R/F1(pos) + macro-F1 + PR-AUC + confusion
  at 0.5 and val-tuned threshold, majority baseline, target-only context ablation,
  `results.{json,md}` + model artifact.
- **Real-test eval + 2×2 comparison (multi-seed, K=3)**: the test split is real, quality-filtered
  Abg-CoQA (`build_abg_test.py`; 72 turns / 28 unseen stories). We train **four** ModernBERTs —
  {synthetic, real-Abg-CoQA (`build_abg_train.py`, 79 stories)} × {full-context, question-only} —
  each over **3 seeds**, all on the same real test; best checkpoint by **val PR-AUC**. Real-test
  PR-AUC mean ± std (base rate 0.29): synthetic full **0.37±0.03** / q-only **0.54±0.07**; real
  full **0.34±0.06** / q-only **0.46±0.08**; majority 0.29, position 0.34. Findings (± bands):
  (a) **our synthetic training matches / slightly beats real** — synthetic mean ≥ real mean in
  every cell, bands overlap → "at least a tie, trending synthetic-better"; (b) **dialogue history
  hurts** — question-only > full-context (synthetic bands non-overlapping); (c) question-only
  clears baselines, full-context barely; (d) de-confounding held. **Key methodology note:** a
  single earlier run said "real beats synthetic" — that was GPU/seed noise (±0.03–0.08 at n=72);
  multi-seed averaging corrected it. Details in `ambiguity_detection/results/` + `RESULT_SUMMARY.md`.
