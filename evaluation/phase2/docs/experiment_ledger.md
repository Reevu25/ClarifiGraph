# ClarifiGraph — Ambiguity Detection: Experiment Ledger

Every experiment we ran, in **chronological order**. For each: what we were testing, the results in
a table, what we inferred, and what to try next. Multi-seed detail (per-seed values) follows each
main table. Read top-to-bottom to follow the whole story.

**Three generations.** Exp 1–7 work out the training recipe at a fixed 79 stories; Exp 8–15 scale
the data from 100 to 400 stories on a fixed 203-example test; Exp 16–20 are the matched
real-vs-synthetic design — the current setup, whose code is in `../code/`. Exp 16–20 are explained
for a reader in `task_and_metrics.md`, `data_construction.md`, `training_method.md` and
`results.md`; Exp 1–15 documents are in `../exp1-15/`. Raw result files are not included in this
repo: every number is in this ledger, per-seed values in each experiment's toggle.

**Task.** Per-turn binary classification — is a user turn *ambiguous* (needs clarification) or not —
with **ModernBERT-base**, class-weighted CE, `sdpa`, fp16, best checkpoint by **val PR-AUC**.
**Headline metric = PR-AUC** (threshold-free, positive-class-focused). We also report a val-tuned
threshold for precision/recall/F1.

**How to read the numbers**
- **PR-AUC** — area under precision-recall; **compare to the base rate** (a random/constant model
  scores ≈ base rate). Higher = better ranking of ambiguous turns.
- **± is the std over that experiment's seeds** (each section gives its seed count; 5 for Exp 16–20). **Read the bands:** if two configs' ±bands overlap,
  the difference is within GPU/seed noise, *not* a real gap.
- **Two baselines** per real-test run: **majority** (= base rate) and **position-probe** (logistic
  regression on turn *counts* only — the "can you cheat by counting turns?" ceiling).
- **Full context** = model reads the whole dialogue (`input_text`); **Question-only** = model reads
  only `[CTX] story + target question` (`target_only_text`), history stripped — the ablation for
  "does dialogue history help?".

**⚠️ The one caveat that colors everything:** the real test sets are small, so **fixed seeds are not
reproducible** (fp16/cuDNN non-determinism) — retraining shifts PR-AUC by ±0.03–0.08, and even a
3-seed *mean* has run-to-run variance (~±0.03). Prefer non-overlapping bands and directional trends
over single means.

---

## At a glance

| # | Experiment | Test set | Headline finding |
|---|---|---|---|
| 1 | Iteration-1 shakedown | synthetic (37) | Pipeline works; full-context > ablation *on synthetic* |
| 2 | Real Abg-CoQA test | real (72) | **Flips:** question-only > full-context on real data |
| 3 | PR-AUC checkpoint selection | real (72) | Kept threshold-free selection; numbers noisy |
| 4 | 2×2 synthetic-vs-real (1 seed) | real (72) | *Looked* like real > synthetic — later shown = noise |
| 5 | 2×2 multi-seed (K=3) | real (72) | **Synthetic matches/beats real**; question-only > full |
| 6 | 3×2 (+V2 full-context recipe) | real (72) | Keeping full context (V2) **hurts**; keep V1 (jitter) |
| 7 | 4×2 (+V3 matched-depth) | real (72) | V3 **recovers** V2's loss but only **ties** V1; q-only still best |
| 8 | Scaling 79→127 stories (PR-AUC) | **new** (203) | Synthetic q-only scales 0.49→0.56; **beats real** |
| 9 | Scaling + P/R/F1 metrics | **new** (203) | Paper metrics: q-only F1 ≈ 0.62; scaling signal *milder* on re-run |
| 10 | 5-seed re-run of Exp 9 | **new** (203) | Scaling signal **doesn't reproduce a 3rd time**; q-only F1 ≈ 0.62–0.65 **does** |
| 11 | Scale 200 only, full per-seed metrics | **new** (203) | PR-AUC flat across 3 scales; real q-only recall hits **1.000 in 4/5 seeds** |
| 12 | Scales 250+300 together | **new** (203) | Synthetic q-only PR-AUC **finally trends up 3 checkpoints straight**; real over-firing spreads to full-context too |
| 13 | Scales 350+400 together | **new** (203) | Synthetic q-only PR-AUC streak **breaks at 350**, partially recovers at 400 — not monotonic; real full-context PR-AUC hits its **highest value yet** (0.482) |
| 14 | **All 7 scales × 10 seeds, ONE run**, question-only | **new** (203) | **Scaling curve is FLAT** (slope p=0.43); every earlier “trend” was seed noise (spread 0.050 → 0.011). Synthetic-vs-real balance gap **confirmed at all 7 scales** |
| 15 | Volume-matched synthetic (both modes, 7 scales) | **new** (203) | Synthetic subsampled to real’s own example count: **balance gap survives** (macro-F1/recall, question-only) but **PR-AUC advantage does not** — real wins PR-AUC once volume is equalized, p<0.001 at all 7 scales |
| 16 | Matched real-vs-syn, **one dialogue per story** (7 scales × 5 seeds) | **new** (356, rebuilt) | Synthetic wins PR-AUC 6/7 scales; but **every trained model loses the majority baseline on macro-F1** — val/test prior mismatch (44% vs 21%) makes all four thresholded metrics uninformative. PR-AUC the only usable column |
| 17 | Exp 16 + **entirety test** (`clr_ans` turns) + **test-recipe val** | **new** (522) | The val fix works: real's pinned over-firing is gone. **Synthetic separates cleanly from scale 250 on — 1.44–1.48× the PR-AUC floor vs real's 1.04–1.13× at any scale** (p<0.05 at 300 and 400), and wins recall/F1 **7/7**. But the separation traces to the **test change, not the val fix** (re-scoring on Exp 16's identical 356 subset: mean Δ −0.006), and 13 of 14 configs still trail the majority baseline on macro-F1 |
| 18 | **FULL CONTEXT** version of Exp 17 (same training rows, serialization only) | **new** (645) | **Negative result, and the position probe is what shows it: 0 of 14 configs beat turn-counting** (best `real300` 0.143 vs probe 0.150; a depth-only oracle reaches 0.278). Exp 6's V2 finding reproduced at scale with a matched design. Synthetic's Exp 17 advantage **reverses** — syn wins 2/7 here vs 6/7 — consistent with its depth confound (turn 3 = 100% positive) being anti-correlated with real's |
| 19 | Exp 17, question-only, but test = **ALL 500 stories** (not just pool A) | **new** (2095) | Same direction as Exp 17, sharper: synthetic wins PR-AUC **7/7** (real dips *below* its own 0.048 floor at 4/7 scales; `syn400` reaches 1.72× it), recall 7/7, F1 7/7. At 4.8% positive the majority-class macro-F1 baseline (0.488) is unusually strong and **0 of 14 configs clear it** |
| 20 | Exp 18, full context, test = **ALL 500 stories** | **new** (2674) | Confirms Exp 18 on an independent test: only **2 of 14 configs** (`real350`, `real400`) edge past their own position probe, by ~3%; all 7 synthetic configs stay below theirs. Real now dominates synthetic broadly (PR-AUC 6/7, precision 7/7, F1 7/7) — the q-only-favours-synthetic / full-context-favours-real flip **replicates on a second, independently built test set** |

**Recipe legend.** **V1** = prior-turn jitter + 1 hard-negative reply (positional de-confounding).
**V2** = keep all priors, no jitter, no hard-negative (naive full context). **V3** = V2 + matched-depth
negatives from unambiguous dialogues. **Real** = trained on real Abg-CoQA turns (same stories).

---

## Experiment 1 — Iteration-1 pipeline shakedown
*(commit `7062b73`)*

**Goal.** End-to-end sanity check: does the whole pipeline (convert → Kaggle train → eval) run, and
does the model beat trivial baselines? Test was a small **synthetic** held-out split (agreement with
our own pipeline, not real ambiguity).

**Setup.** Synthetic 37-example test · base rate 0.41 · single run · checkpoint by macro-F1.

| Model / baseline | PR-AUC |
|---|---|
| **Full context** | **0.573** |
| Question-only (ablation) | 0.423 |
| Position-probe | 0.464 |
| Majority (base rate) | 0.405 |

**Inference.** Pipeline is sound; full-context beats the ablation — but this only measures agreement
with our synthetic labels, and the deepest-turn depth confound was still present.
**What more.** Test on *real* human-annotated ambiguity — the actual question.

---

## Experiment 2 — Real Abg-CoQA test introduced
*(commit `f174982`)*

**Goal.** Does training on synthetic data **transfer to real** ambiguity detection? Replaced the
synthetic test with a real, quality-filtered Abg-CoQA test on **unseen** stories.

**Setup.** Real 72-example test (21 amb / 51 non) · base rate 0.29 · single run · checkpoint by macro-F1.

| Model | PR-AUC |
|---|---|
| **Question-only** | **0.596** |
| Full context | 0.401 |
| (both beat majority 0.29 / position ≈ 0.34) | |

**Inference.** **The story flips on real data** — question-only *beats* full-context. Full-context
appears to over-fit synthetic dialogue structure that doesn't transfer; the story + bare question
carries the signal.
**What more.** The result was single-run; confirm with a threshold-free selection metric and seeds.

---

## Experiment 3 — PR-AUC checkpoint selection
*(commit `7bef50c`, "v7")*

**Goal.** Switch checkpoint selection from macro-F1 (fixed-0.5, class-balanced) to **val PR-AUC**
(threshold-free, positive-focused) — a cleaner criterion for ranking quality — and see the effect.

**Setup.** Real 72-example test · base rate 0.29 · single run · **checkpoint by val PR-AUC**.

| Model | PR-AUC |
|---|---|
| **Question-only** | **0.494** |
| Full context | 0.423 |

**Inference.** Same ordering (question-only > full), lower headline — pure single-run noise vs Exp 2.
Kept PR-AUC selection anyway (correct criterion). Made the need for multi-seed obvious.
**What more.** Multi-seed to separate signal from GPU noise; add a real-training baseline.

---

## Experiment 4 — 2×2 synthetic-vs-real training (single seed)
*(commit `519a6ce`, "v8")*

**Goal.** Is our **synthetic** training as good as training on **real** Abg-CoQA turns (same 79
stories)? First 2×2: {synthetic, real} × {full, question-only}.

**Setup.** Real 72-example test · base rate 0.29 · **single seed** · checkpoint by val PR-AUC.

| Trained on \ Input | Full context | Question-only |
|---|---|---|
| Synthetic | 0.32 | 0.44 |
| Real Abg-CoQA | 0.38 | **0.58** |

**Inference.** *Looked* like "real beats synthetic" — but single-seed, so untrustworthy.
**What more.** Multi-seed — this is exactly the kind of gap that noise fabricates.

---

## Experiment 5 — 2×2 multi-seed (K=3) ✅ the corrected 2×2
*(commit `f9de869`, "v10")*

**Goal.** Re-run Exp 4 over **3 seeds** with mean±std to see whether "real beats synthetic" survives.

**Setup.** Real 72-example test · base rate 0.29 · **3 seeds** · checkpoint by val PR-AUC.

| Trained on \ Input | Full context | Question-only |
|---|---|---|
| **Synthetic** | 0.37 ± 0.03 | **0.54 ± 0.07** |
| Real Abg-CoQA | 0.34 ± 0.06 | 0.46 ± 0.08 |

Baselines: majority 0.29 · position-probe ≈ 0.34.

**Inference.** **"Real beats synthetic" was noise.** Multi-seed shows **synthetic ≥ real in every
cell** (bands overlap → at least a tie, trending synthetic-better). And **question-only > full-context**
in both regimes — history hurts. De-confounding held (position-probe near the floor on real).
**What more.** Add more synthetic recipes (does keeping full context help?); scale the data.

---

## Experiment 6 — 3×2: add V2 (keep-full-context recipe)
*(Kaggle kernel v11 · committed locally `e8a8b51`)*

**Goal.** The jitter (V1) breaks the depth confound by *dropping* prior turns — but that discards real
context. **V2** keeps all priors (no jitter, no hard-negative). Does keeping full context beat V1 on
full-context? 3 sources × 2 inputs × 3 seeds = 18 runs, same 79 stories.

**Setup.** Real 72-example test · base rate 0.29 · 3 seeds.

| Trained on \ Input | Full context | Question-only |
|---|---|---|
| **Synthetic V1 (jitter)** | 0.349 ± 0.023 | **0.535 ± 0.053** |
| **Synthetic V2 (full priors)** | 0.309 ± 0.026 | 0.427 ± 0.016 |
| Real Abg-CoQA | 0.346 ± 0.019 | 0.476 ± 0.020 |

Baselines: **majority 0.292 · position-probe 0.338**.

<details><summary>Per-seed PR-AUC</summary>

- `synthetic_full`: [0.370, 0.361, 0.316] · `synthetic_qonly`: [0.471, 0.601, 0.532]
- `v2_full`: [0.276, 0.311, 0.339] · `v2_qonly`: [0.438, 0.405, 0.439]
- `real_full`: [0.350, 0.366, 0.320] · `real_qonly`: [0.488, 0.449, 0.492]
</details>

**Inference.** **Keeping full context HURT.** V2 full-context (0.309) is *below* the position-probe
(0.338) — the naive "keep all priors" re-creates the depth shortcut ("deepest turn = ambiguous"), and
the model learns *less* than counting turns. V2 also worse on question-only. **Keep V1.**
**What more.** V3 — keep full context but break the confound with real counterexamples (matched-depth
negatives), the only construction that could make full-context genuinely work.

---

## Experiment 7 — 4×2: add V3 (matched-depth negatives)
*(Kaggle kernel v12)*

**Goal.** Does **V3** (full priors + matched-depth negatives from the 25 unambiguous-dialogue stories)
fix V2's failure and let full-context win? 4 sources × 2 inputs × 3 seeds = 24 runs, same 79 stories.
*Note: de-confounding was partial — only 50 depth-2 negatives vs 173 positives → depth-2 went ~100%→78% positive.*

**Setup.** Real 72-example test · base rate 0.29 · 3 seeds.

| Trained on \ Input | Full context | Question-only |
|---|---|---|
| **Synthetic V1 (jitter)** | 0.346 ± 0.029 | **0.597 ± 0.070** |
| **Synthetic V2 (full priors)** | 0.302 ± 0.029 | 0.503 ± 0.157 |
| **Synthetic V3 (matched-depth)** | 0.353 ± 0.025 | 0.424 ± 0.048 |
| Real Abg-CoQA | 0.404 ± 0.049 | 0.494 ± 0.088 |

Baselines: **majority 0.292 · position-probe 0.338**.

<details><summary>Per-seed PR-AUC</summary>

- `V1_full`: [0.314, 0.341, 0.384] · `V1_qonly`: [0.545, 0.697, 0.551]
- `V2_full`: [0.342, 0.285, 0.279] · `V2_qonly`: [0.382, 0.725, 0.402]
- `V3_full`: [0.326, 0.386, 0.348] · `V3_qonly`: [0.426, 0.481, 0.364]
- `real_full`: [0.368, 0.474, 0.370] · `real_qonly`: [0.486, 0.391, 0.605]
</details>

**Inference.** **V3 recovered V2's loss** (full-context 0.302 → 0.353, back to V1's ~0.35) — the
matched-depth mechanism works — **but only ties V1, doesn't beat it**, and both sit barely above the
position-probe (0.338). V3 *hurt* question-only (0.424) by adding negatives to a mode with no depth
confound. **Real full-context "won" this run (0.404) — but that's one lucky seed (0.474); bands
overlap → noise.** Question-only V1 (0.597) is still the clear winner.
**What more.** More unambiguous data for full flattening + PoE head; but the practical answer is
**question-only V1**. Move to a leakage-free test + scaling.

---

## Experiment 8 — Scaling on the NEW leakage-free test (PR-AUC)
*(Kaggle kernel `scaling-new-test`)*

**Goal.** Two changes at once: (a) a **new leakage-free test** — the old test was carved from
`coqa_abg_train`, which *contains* the whole synthetic pool, so it leaks under scaling; the new one is
`coqa_abg_test` (CoQA dev, **0 overlap** with the pool), 203 ex / 78 pos, restricted to 82 human-verified
non-temporal stories. (b) **Data scaling:** V1 & real at **100-attempted (79 working)** vs
**150-attempted (127 working)** stories. Does more synthetic data help? 2 sources × 2 scales × 2
inputs × 3 seeds = 24 runs.

**Setup.** **New** 203-example test · base rate 0.38 · 3 seeds.

| Trained on \ Input | Full context | Question-only |
|---|---|---|
| Synthetic — 100 (79 work) | 0.386 ± 0.036 | 0.492 ± 0.020 |
| **Synthetic — 150 (127 work)** | 0.410 ± 0.046 | **0.562 ± 0.006** |
| Real — 100 (79 work) | 0.403 ± 0.021 | 0.502 ± 0.003 |
| Real — 150 (127 work) | 0.447 ± 0.014 | 0.521 ± 0.027 |

Baselines: **majority 0.384 · position-probe 0.470**.

<details><summary>Per-seed PR-AUC</summary>

- `syn100_full`: [0.421, 0.401, 0.336] · `syn100_qonly`: [0.518, 0.471, 0.488]
- `syn150_full`: [0.418, 0.462, 0.350] · `syn150_qonly`: [0.556, 0.561, 0.570]
- `real100_full`: [0.378, 0.404, 0.428] · `real100_qonly`: [0.506, 0.500, 0.500]
- `real150_full`: [0.467, 0.440, 0.435] · `real150_qonly`: [0.556, 0.516, 0.490]
</details>

**Inference.** **Scale matters (this run):** synthetic question-only jumps **0.492 → 0.562** from
100→150 stories with **non-overlapping** bands — the first clean "more data → better" signal. And
**synthetic q-only at 150 (0.562) beats real (0.521)** — our scalable data is *ahead* of the human set
at 127 stories. The new test also **tightened the noise** (std down to ±0.006–0.046). **Caveat:**
position-probe is 0.470 here (real Abg-CoQA has genuine depth↔label structure), so *every full-context
model sits at/below it* — only question-only clears it.
**What more.** Re-run to check the scaling signal's robustness; add precision/recall/F1 for paper comparison.

---

## Experiment 9 — Scaling + paper-comparison metrics
*(Kaggle kernel v14 — same design as Exp 8, re-run with metrics)*

**Goal.** Add positive-class **precision / recall / F1 @ val-tuned threshold** (for comparison with
published Abg-CoQA numbers) and check whether Exp 8's scaling signal reproduces.

**Setup.** **New** 203-example test · base rate 0.38 · 3 seeds.

**PR-AUC**

| Trained on \ Input | Full context | Question-only |
|---|---|---|
| Synthetic — 100 (79 work) | 0.401 ± 0.009 | 0.520 ± 0.044 |
| Synthetic — 150 (127 work) | 0.419 ± 0.042 | 0.527 ± 0.015 |
| Real — 100 (79 work) | 0.393 ± 0.030 | 0.531 ± 0.029 |
| Real — 150 (127 work) | 0.437 ± 0.044 | 0.513 ± 0.012 |

Baselines: majority 0.384 · position-probe 0.470.

**Positive (ambiguous) class @ val-tuned threshold** — *the paper-comparison table*

| Config | Precision | Recall | F1 | macro-F1 |
|---|---|---|---|---|
| `syn100_full` | 0.403 ± 0.015 | 0.769 ± 0.093 | 0.526 ± 0.012 | 0.454 ± 0.053 |
| `syn100_qonly` | 0.488 ± 0.015 | 0.853 ± 0.066 | **0.620 ± 0.030** | 0.412 ± 0.013 |
| `syn150_full` | 0.401 ± 0.024 | 0.803 ± 0.079 | 0.532 ± 0.002 | 0.432 ± 0.074 |
| `syn150_qonly` | 0.499 ± 0.008 | 0.822 ± 0.072 | **0.620 ± 0.021** | **0.448 ± 0.036** |
| `real100_full` | 0.364 ± 0.018 | 0.769 ± 0.137 | 0.492 ± 0.040 | 0.364 ± 0.054 |
| `real100_qonly` | 0.497 ± 0.005 | 0.938 ± 0.088 | **0.648 ± 0.018** | 0.376 ± 0.065 |
| `real150_full` | 0.370 ± 0.015 | 0.825 ± 0.111 | 0.510 ± 0.035 | 0.353 ± 0.031 |
| `real150_qonly` | 0.486 ± 0.001 | 0.902 ± 0.049 | 0.631 ± 0.013 | 0.372 ± 0.030 |

**Inference.**
- **Paper-comparable headline:** question-only positive-**F1 ≈ 0.62** (synthetic) / **0.63–0.65** (real).
- Models **over-fire "ambiguous"**: high recall (0.77–0.94), moderate precision (0.36–0.50).
- **Real q-only edges synthetic on positive-F1 (via recall)** — but **synthetic wins macro-F1**
  (0.448 vs 0.372 @150): real's near-total recall wrecks the negative class, so **synthetic is the
  better-balanced detector**.
- **Scaling signal is milder here:** synthetic q-only 0.520→0.527 (**flat**, overlapping) vs Exp 8's
  0.492→0.562. The two runs **disagree on magnitude** — direction is up in both, but it's a mild
  ~+0.04 lift *within the run-to-run noise floor*, not a clean jump.
**What more.** Scale to the full 628 stories + more seeds / deterministic training to nail "scale
matters"; a clean question-only track (independent of jitter) for a pristine full-vs-question ablation.

---

## Experiment 10 — Scaling + paper-comparison metrics, 5-seed re-run
*(Kaggle kernel v15 — identical design to Exp 9, `SEEDS=[42,43,44,45,46]` instead of `[42,43,44]`; no other configs touched)*

**Goal.** Exp 9's scaling signal (0.520→0.527, flat) disagreed sharply with Exp 8's (0.492→0.562) —
too close to call with 3 seeds. Re-run the same 8-config grid with **5 seeds** to get a tighter
variance estimate on both the scaling delta and the paper-comparison P/R/F1 numbers.

**Setup.** **New** 203-example test · base rate 0.38 · **5 seeds** · checkpoint by val PR-AUC.

**PR-AUC**

| Trained on \ Input | Full context | Question-only |
|---|---|---|
| Synthetic — 100 (79 work) | 0.440 ± 0.051 | 0.508 ± 0.031 |
| Synthetic — 150 (127 work) | 0.399 ± 0.029 | 0.530 ± 0.031 |
| Real — 100 (79 work) | 0.426 ± 0.030 | 0.508 ± 0.048 |
| Real — 150 (127 work) | 0.443 ± 0.040 | 0.522 ± 0.017 |

Baselines: majority 0.384 · position-probe 0.470.

**Positive (ambiguous) class @ val-tuned threshold** — *the paper-comparison table*

| Config | Precision | Recall | F1 | macro-F1 |
|---|---|---|---|---|
| `syn100_full` | 0.448 ± 0.077 | 0.538 ± 0.263 | 0.446 ± 0.079 | 0.490 ± 0.065 |
| `syn100_qonly` | 0.484 ± 0.009 | 0.864 ± 0.033 | **0.620 ± 0.014** | 0.391 ± 0.021 |
| `syn150_full` | 0.384 ± 0.008 | 0.818 ± 0.095 | 0.520 ± 0.018 | 0.390 ± 0.054 |
| `syn150_qonly` | 0.494 ± 0.009 | 0.848 ± 0.079 | **0.623 ± 0.022** | **0.422 ± 0.053** |
| `real100_full` | 0.408 ± 0.042 | 0.600 ± 0.175 | 0.475 ± 0.062 | 0.493 ± 0.050 |
| `real100_qonly` | 0.491 ± 0.007 | 0.904 ± 0.068 | **0.636 ± 0.021** | 0.389 ± 0.033 |
| `real150_full` | 0.393 ± 0.015 | 0.838 ± 0.112 | 0.533 ± 0.026 | 0.401 ± 0.077 |
| `real150_qonly` | 0.493 ± 0.003 | 0.973 ± 0.024 | **0.654 ± 0.007** | 0.348 ± 0.020 |

<details><summary>Per-seed test PR-AUC</summary>

- `syn100_full`: [0.394, 0.476, 0.497, 0.470, 0.365] · `syn100_qonly`: [0.480, 0.491, 0.503, 0.500, 0.568]
- `syn150_full`: [0.378, 0.391, 0.364, 0.444, 0.419] · `syn150_qonly`: [0.511, 0.587, 0.497, 0.523, 0.532]
- `real100_full`: [0.383, 0.434, 0.401, 0.462, 0.452] · `real100_qonly`: [0.502, 0.482, 0.447, 0.591, 0.516]
- `real150_full`: [0.497, 0.446, 0.394, 0.476, 0.403] · `real150_qonly`: [0.542, 0.500, 0.504, 0.539, 0.524]
</details>

**Inference.**
- **"Scale matters" does not survive a third run.** Synthetic q-only 100→150: **+0.022** here
  (0.508→0.530, bands overlap), vs Exp 9's +0.007 and Exp 8's +0.070 — three multi-seed runs of the
  *same* comparison give three different magnitudes, none close to reproducing Exp 8. **Treat the
  100→150 scaling claim as unconfirmed / noise-floor** until a much bigger jump in scale or a
  deterministic training setup is used.
- **Full-context scaling even flipped sign this run**: syn100_full (0.440) → syn150_full (0.399) is a
  *decrease* — the third different direction/magnitude across Exp 8 (up strongly), Exp 9 (up mildly),
  Exp 10 (down). Full-context is simply not a reliable signal at this data/seed scale.
- **The paper-comparison headline reproduces cleanly**, though: question-only positive-F1 sits at
  **0.62–0.65** across synthetic and real, at both scales — same range as Exp 9 despite the PR-AUC
  scaling noise. This is now the most defensible number to report.
- **Real's recall-vs-balance trade-off sharpens with more seeds**: `real150_qonly` recall climbs to
  **0.973 ± 0.024** (from Exp 9's 0.902) with the **worst macro-F1** (0.348) of the whole grid — near-
  total recall increasingly looks systematic, not a lucky seed. `syn150_qonly` keeps the best
  macro-F1 balance (0.422) — reconfirms **synthetic q-only is the better-balanced detector**.
**What more.** Stop chasing the 100→150 scaling claim at this noise floor — either jump to a much
larger scale (300+ stories) or fix the seed/GPU non-determinism before re-testing it. The stable,
reportable result from Exp 9+10 is the **paper-comparison table**: question-only positive-F1 ≈ 0.62–0.65.

---

## Experiment 11 — Scale 200 only (single-scale run, full per-seed metrics)
*(Kaggle kernel v16 — first run of the new single-scale notebook design: `TRAIN_SCALE="200"`, no
100/150 configs re-trained. Every metric — PR-AUC, precision/recall/F1 @ tuned, macro-F1,
precision/recall/F1 @ 0.5 — now records both mean±std AND the full per-seed list, not just PR-AUC.)*

**Goal.** Get scale-200's own numbers (167 working stories) without re-spending budget re-training
100/150, which already have Exp 8–10. Same 4-config × 5-seed grid shape as before, one scale only.

**Setup.** **New** 203-example test · base rate 0.38 · 5 seeds · checkpoint by val PR-AUC.

**PR-AUC**

| Trained on \ Input | Full context | Question-only |
|---|---|---|
| Synthetic — 200 (167 work) | 0.403 ± 0.015 | 0.509 ± 0.019 |
| Real — 200 (167 work) | 0.462 ± 0.034 | 0.513 ± 0.038 |

Baselines: majority 0.384 · position-probe 0.470.

**Positive (ambiguous) class @ val-tuned threshold**

| Config | Precision | Recall | F1 | macro-F1 |
|---|---|---|---|---|
| `syn200_full` | 0.384 ± 0.011 | 0.787 ± 0.066 | 0.515 ± 0.016 | 0.411 ± 0.044 |
| `syn200_qonly` | 0.497 ± 0.012 | 0.869 ± 0.031 | **0.632 ± 0.011** | **0.424 ± 0.039** |
| `real200_full` | 0.457 ± 0.060 | 0.562 ± 0.323 | 0.445 ± 0.089 | 0.460 ± 0.113 |
| `real200_qonly` | 0.492 ± 0.005 | 0.976 ± 0.048 | **0.654 ± 0.016** | 0.342 ± 0.018 |

<details><summary>Per-seed values (all 5 metrics, not just PR-AUC)</summary>

- `syn200_full`: PR-AUC [0.423, 0.388, 0.383, 0.413, 0.408] · precision [0.379, 0.400, 0.369, 0.381, 0.391] ·
  recall [0.885, 0.769, 0.795, 0.679, 0.808] · F1 [0.531, 0.526, 0.504, 0.488, 0.527] ·
  macro-F1 [0.348, 0.460, 0.371, 0.451, 0.425]
- `syn200_qonly`: PR-AUC [0.523, 0.507, 0.473, 0.518, 0.525] · precision [0.496, 0.489, 0.489, 0.520, 0.489] ·
  recall [0.827, 0.853, 0.920, 0.867, 0.880] · F1 [0.620, 0.621, 0.639, 0.650, 0.629] ·
  macro-F1 [0.445, 0.413, 0.376, 0.488, 0.399]
- `real200_full`: PR-AUC [0.460, 0.458, 0.505, 0.485, 0.403] · precision [0.385, 0.467, 0.520, 0.523, 0.389] ·
  recall [0.987, 0.269, 0.333, 0.295, 0.923] · F1 [0.554, 0.341, 0.406, 0.377, 0.548] ·
  macro-F1 [0.293, 0.528, 0.566, 0.555, 0.358]
- `real200_qonly`: PR-AUC [0.497, 0.463, 0.549, 0.494, 0.565] · precision [0.493, 0.493, 0.493, 0.482, 0.497] ·
  recall [1.000, 1.000, 1.000, 0.880, 1.000] · F1 [0.661, 0.661, 0.661, 0.623, 0.664] ·
  macro-F1 [0.330, 0.330, 0.330, 0.377, 0.345]
</details>

**Inference.**
- **PR-AUC is flat across all three scales now (100→150→200), for both q-only tracks**: synthetic
  0.508→0.530→0.509, real 0.508→0.522→0.513 — up slightly then back down, not a trend. Three scale
  points now confirm what Exp 10 already suspected: **no detectable PR-AUC scaling benefit** from
  79→127→167 working stories.
- **Real's over-firing pathology is now unmistakable, not just "the worst macro-F1"**: `real200_qonly`
  recall hits **literal 1.000 in 4 of 5 seeds** (the 5th is 0.880) — the model is trending toward
  *always* predicting "ambiguous" regardless of scale, and macro-F1 (0.342) keeps sliding
  (0.389→0.348→0.342 across 100→150→200). This isn't seed noise; it's a systematic degradation.
- **Synthetic q-only stays the best-balanced detector, and the gap to real is widening**: macro-F1
  0.391→0.422→0.424 (synthetic, stable/improving) vs 0.389→0.348→0.342 (real, declining) — at 200 the
  two are no longer close.
- **`real200_full`'s recall is wildly unstable** ([0.987, 0.269, 0.333, 0.295, 0.923]) — its
  PR-AUC happens to look monotonically increasing across scales (0.426→0.443→0.462) but that single
  clean-looking trend sits on top of a metric with std=0.323 on recall alone; treat it as noise, not
  a real full-context finding.
- Paper-comparison headline **still holds at a 3rd scale**: question-only positive-F1 ≈ **0.63**
  (synthetic) / **0.65** (real), consistent with Exp 9/10.

**What more.** The per-seed granularity now recorded for every metric (not just PR-AUC) is what
would let a future run compute confidence intervals or paired significance tests properly — worth
using if a paper draft needs it. Real's recall-saturation trend is now strong enough to be worth
investigating directly (is it a training/calibration issue, or a genuine property of the real data's
class balance at this scale?) rather than just noting it.

---

## Experiment 12 — Scales 250 + 300 together (multi-scale grid, kernel v17)
*(First run of the multi-scale notebook design: `TRAIN_SCALES=["250","300"]`, both scales trained
in one kernel run — 8 configs × 5 seeds = 40 runs. Same per-metric mean±std + full per-seed
recording as Exp 11.)*

**Goal.** Add two more scale checkpoints (210 and 251 working stories) to the curve, training both
together in one run since the user wasn't time-constrained. Does the 5th data point (300) finally
show a real PR-AUC trend, or does the noise floor from Exp 8–11 persist?

**Setup.** **New** 203-example test · base rate 0.38 · 5 seeds · checkpoint by val PR-AUC.

**PR-AUC**

| Trained on \ Input | Full context | Question-only |
|---|---|---|
| Synthetic — 250 (210 work) | 0.419 ± 0.038 | 0.538 ± 0.029 |
| Real — 250 (210 work) | 0.439 ± 0.012 | 0.542 ± 0.016 |
| Synthetic — 300 (251 work) | 0.424 ± 0.031 | 0.558 ± 0.024 |
| Real — 300 (251 work) | 0.427 ± 0.047 | 0.516 ± 0.013 |

Baselines: majority 0.384 · position-probe 0.470.

**Positive (ambiguous) class @ val-tuned threshold**

| Config | Precision | Recall | F1 | macro-F1 |
|---|---|---|---|---|
| `syn250_full` | 0.396 ± 0.013 | 0.769 ± 0.023 | 0.523 ± 0.011 | 0.450 ± 0.033 |
| `syn250_qonly` | 0.486 ± 0.004 | 0.861 ± 0.036 | **0.622 ± 0.011** | 0.401 ± 0.023 |
| `real250_full` | 0.400 ± 0.027 | 0.772 ± 0.109 | 0.523 ± 0.024 | 0.435 ± 0.095 |
| `real250_qonly` | 0.498 ± 0.009 | 0.968 ± 0.033 | **0.658 ± 0.003** | 0.370 ± 0.049 |
| `syn300_full` | 0.395 ± 0.007 | 0.785 ± 0.064 | 0.525 ± 0.011 | **0.439 ± 0.040** |
| `syn300_qonly` | 0.491 ± 0.005 | 0.835 ± 0.042 | 0.618 ± 0.009 | 0.425 ± 0.034 |
| `real300_full` | 0.390 ± 0.014 | 0.936 ± 0.041 | 0.550 ± 0.012 | 0.342 ± 0.062 |
| `real300_qonly` | 0.491 ± 0.003 | 0.944 ± 0.055 | **0.645 ± 0.016** | 0.362 ± 0.029 |

<details><summary>Per-seed values (all 5 metrics)</summary>

- `syn250_full`: PR-AUC [0.377,0.372,0.436,0.465,0.446] · precision [0.391,0.380,0.413,0.389,0.409] ·
  recall [0.756,0.808,0.756,0.744,0.782] · F1 [0.515,0.516,0.534,0.511,0.537] · macro-F1 [0.444,0.394,0.489,0.445,0.475]
- `syn250_qonly`: PR-AUC [0.566,0.554,0.554,0.531,0.485] · precision [0.482,0.493,0.488,0.481,0.489] ·
  recall [0.907,0.893,0.813,0.827,0.867] · F1 [0.630,0.635,0.610,0.608,0.625] · macro-F1 [0.360,0.404,0.430,0.404,0.406]
- `real250_full`: PR-AUC [0.428,0.440,0.433,0.461,0.431] · precision [0.402,0.423,0.366,0.435,0.374] ·
  recall [0.603,0.808,0.859,0.692,0.897] · F1 [0.482,0.555,0.513,0.535,0.528] · macro-F1 [0.502,0.495,0.319,0.537,0.321]
- `real250_qonly`: PR-AUC [0.552,0.522,0.562,0.551,0.526] · precision [0.515,0.497,0.497,0.490,0.493] ·
  recall [0.907,0.960,1.000,0.987,0.987] · F1 [0.657,0.655,0.664,0.655,0.658] · macro-F1 [0.463,0.375,0.345,0.327,0.342]
- `syn300_full`: PR-AUC [0.429,0.401,0.382,0.474,0.432] · precision [0.399,0.389,0.385,0.405,0.399] ·
  recall [0.756,0.897,0.795,0.769,0.705] · F1 [0.522,0.543,0.519,0.531,0.509] · macro-F1 [0.461,0.373,0.415,0.471,0.476]
- `syn300_qonly`: PR-AUC [0.548,0.558,0.590,0.521,0.574] · precision [0.492,0.482,0.496,0.496,0.488] ·
  recall [0.813,0.907,0.853,0.787,0.813] · F1 [0.613,0.630,0.627,0.608,0.610] · macro-F1 [0.440,0.360,0.434,0.459,0.430]
- `real300_full`: PR-AUC [0.389,0.370,0.504,0.438,0.436] · precision [0.382,0.374,0.415,0.383,0.395] ·
  recall [0.910,0.949,0.872,0.962,0.987] · F1 [0.538,0.536,0.562,0.547,0.564] · macro-F1 [0.339,0.276,0.458,0.304,0.335]
- `real300_qonly`: PR-AUC [0.514,0.500,0.514,0.510,0.541] · precision [0.493,0.493,0.493,0.490,0.485] ·
  recall [0.920,1.000,1.000,0.947,0.853] · F1 [0.642,0.661,0.661,0.645,0.618] · macro-F1 [0.388,0.330,0.330,0.358,0.402]
</details>

**Inference.**
- **Synthetic question-only PR-AUC finally shows a real-looking trend, not noise.** Full curve now:
  0.508(100) → 0.530(150) → 0.509(200) → **0.538(250) → 0.558(300)**. The last two points are both
  higher than every earlier point, and 200→250→300 is monotonically increasing — the first time in
  5 checkpoints this hasn't just been up-then-down. Still cautious (one prior "trend" at Exp 8 fully
  reversed by Exp 9/10), but this is the strongest scaling signal seen yet, on the source that
  matters most (synthetic, our scalable pipeline data).
- **Real's PR-AUC does not follow**: 0.508(100) → 0.522(150) → 0.513(200) → 0.542(250) → 0.516(300) —
  peaks at 250, drops back at 300. If synthetic's upward trend holds with more scale, this would
  widen the synthetic-over-real gap further.
- **Real's over-firing has now spread to full-context, not just question-only.** `real300_full`
  recall hits **0.936 ± 0.041** (individual seeds up to 0.987) — full-context real recall was noisy
  and much lower at every earlier scale (0.60/0.84/0.56/0.77 at 100/150/200/250). macro-F1 for
  `real300_full` (0.342) is now tied for the **worst in the entire ledger**, matching real
  question-only's low point. Real appears to be systematically drifting toward "always predict
  ambiguous" across *both* input modes as scale increases, not just question-only.
- **Synthetic question-only macro-F1 stays stable and best-balanced**: 0.391/0.422/0.424/0.401/0.425
  across all 5 scales — no degradation, unlike real's 0.389→0.348→0.342→0.370→0.362. The balance gap
  (robust finding #5/#6 in the synthesis) holds at every scale checked so far.
- Paper-comparison headline continues to hold: question-only positive-F1 ≈ **0.62** (synthetic) /
  **0.65** (real) at both new scales, same range as Exp 9–11.

**What more.** If synthetic q-only PR-AUC keeps climbing at 350/400, that would be the first
genuinely confirmed scaling trend after 5 checkpoints of noise — worth prioritizing the next
checkpoint specifically on that question rather than just mechanically incrementing by 50. Also
worth a closer look at *why* real's full-context recall jumped specifically at 300 — check whether
it's a couple of high-recall seeds dominating the mean or a genuine shift.

---

## Experiment 13 — Scales 350 + 400 together (multi-scale grid, kernel v18)
*(Same multi-scale notebook design as Exp 12: `TRAIN_SCALES=["350","400"]`, 8 configs × 5 seeds =
40 runs, one kernel run.)*

**Goal.** Direct test of Exp 12's open question: does synthetic question-only PR-AUC keep climbing
at 350/400, confirming the first genuine scaling trend after 5 checkpoints of noise? 284 working
stories at 350, 314 at 400 (23 stories left unrecovered after 2 retry passes — see
`../exp1-15/scaling_curve.md`'s pipeline-progress ledger for why retrying was stopped there).

**Setup.** Same 203-example new test · base rate 0.38 · 5 seeds · checkpoint by val PR-AUC.

**PR-AUC**

| Trained on \ Input | Full context | Question-only |
|---|---|---|
| Synthetic — 350 (284 work) | 0.413 ± 0.023 | 0.520 ± 0.033 |
| Real — 350 (284 work) | 0.474 ± 0.061 | 0.542 ± 0.031 |
| Synthetic — 400 (314 work) | 0.416 ± 0.017 | 0.551 ± 0.023 |
| Real — 400 (314 work) | 0.482 ± 0.032 | 0.498 ± 0.027 |

Baselines: majority 0.384 · position-probe 0.470.

**Positive (ambiguous) class @ val-tuned threshold**

| Config | Precision | Recall | F1 | macro-F1 |
|---|---|---|---|---|
| `syn350_full` | 0.394 ± 0.004 | 0.769 ± 0.082 | 0.520 ± 0.020 | 0.443 ± 0.027 |
| `syn350_qonly` | 0.496 ± 0.014 | 0.824 ± 0.127 | **0.616 ± 0.050** | 0.441 ± 0.027 |
| `real350_full` | 0.409 ± 0.022 | 0.785 ± 0.140 | 0.532 ± 0.021 | 0.444 ± 0.095 |
| `real350_qonly` | 0.488 ± 0.008 | 0.928 ± 0.050 | **0.639 ± 0.017** | 0.364 ± 0.027 |
| `syn400_full` | 0.385 ± 0.016 | 0.762 ± 0.063 | 0.510 ± 0.018 | 0.422 ± 0.050 |
| `syn400_qonly` | 0.492 ± 0.009 | 0.848 ± 0.029 | **0.622 ± 0.008** | 0.422 ± 0.035 |
| `real400_full` | 0.399 ± 0.025 | 0.928 ± 0.085 | 0.555 ± 0.007 | 0.358 ± 0.098 |
| `real400_qonly` | 0.491 ± 0.004 | 0.965 ± 0.026 | **0.650 ± 0.006** | 0.346 ± 0.028 |

<details><summary>Per-seed values (all 5 metrics)</summary>

- `syn350_full`: PR-AUC [0.435,0.395,0.396,0.392,0.446] · precision [0.392,0.401,0.391,0.393,0.394] ·
  recall [0.718,0.885,0.846,0.731,0.667] · F1 [0.507,0.552,0.534,0.511,0.495] · macro-F1 [0.459,0.417,0.406,0.458,0.477]
- `syn350_qonly`: PR-AUC [0.458,0.538,0.533,0.522,0.551] · precision [0.473,0.512,0.493,0.496,0.507] ·
  recall [0.573,0.853,0.880,0.893,0.920] · F1 [0.518,0.640,0.632,0.638,0.654] · macro-F1 [0.469,0.474,0.411,0.415,0.435]
- `real350_full`: PR-AUC [0.389,0.549,0.534,0.471,0.427] · precision [0.376,0.392,0.419,0.421,0.439] ·
  recall [0.897,0.974,0.795,0.615,0.641] · F1 [0.530,0.559,0.549,0.500,0.521] · macro-F1 [0.329,0.332,0.491,0.526,0.545]
- `real350_qonly`: PR-AUC [0.536,0.554,0.572,0.486,0.563] · precision [0.483,0.478,0.493,0.500,0.486] ·
  recall [0.947,0.853,1.000,0.947,0.893] · F1 [0.640,0.612,0.661,0.654,0.629] · macro-F1 [0.332,0.380,0.330,0.396,0.380]
- `syn400_full`: PR-AUC [0.429,0.440,0.399,0.417,0.393] · precision [0.394,0.366,0.379,0.411,0.372] ·
  recall [0.718,0.718,0.885,0.744,0.744] · F1 [0.509,0.485,0.531,0.530,0.496] · macro-F1 [0.464,0.402,0.348,0.489,0.405]
- `syn400_qonly`: PR-AUC [0.531,0.559,0.567,0.518,0.581] · precision [0.482,0.484,0.496,0.489,0.508] ·
  recall [0.893,0.827,0.813,0.867,0.840] · F1 [0.626,0.611,0.616,0.625,0.633] · macro-F1 [0.369,0.414,0.450,0.406,0.469]
- `real400_full`: PR-AUC [0.489,0.519,0.433,0.511,0.457] · precision [0.382,0.448,0.387,0.390,0.386] ·
  recall [0.974,0.769,0.987,0.910,1.000] · F1 [0.549,0.566,0.556,0.546,0.557] · macro-F1 [0.290,0.546,0.301,0.369,0.287]
- `real400_qonly`: PR-AUC [0.481,0.488,0.552,0.481,0.488] · precision [0.490,0.496,0.493,0.486,0.487] ·
  recall [0.973,0.920,1.000,0.960,0.973] · F1 [0.652,0.645,0.661,0.646,0.649] · macro-F1 [0.338,0.400,0.330,0.335,0.324]
</details>

**Inference.**
- **Exp 12's "3 checkpoints monotonic" streak breaks at 350.** Full synthetic q-only curve:
  0.508(100) → 0.530(150) → 0.509(200) → 0.538(250) → 0.558(300) → **0.520(350)** → 0.551(400). 350
  drops back below even the 250 value; 400 partially recovers but stays below 300's peak. Five
  checkpoints (100–300) looked like they might be settling into a trend; two more (350/400) show
  it's still within the same noisy 0.49–0.56 band this metric has occupied since Exp 8. **Retracting
  Exp 12's framing** — synthetic q-only PR-AUC does not have a confirmed scaling trend after 7
  checkpoints, same conclusion as Exp 11, now on firmer footing (more points, still no monotonic run
  longer than 3).
- **Real full-context PR-AUC hits its highest value yet, two checkpoints in a row.** 0.426(100) →
  0.443(150) → 0.462(200) → 0.439(250) → 0.427(300) → **0.474(350) → 0.482(400)**. Previous max
  across 5 checkpoints was 200's 0.462; both new points clear it, and it's the first time this metric
  has moved in the same direction twice in a row. Too early to call a trend (real full-context has
  reversed itself before — see Exp 9→10), but worth watching specifically, since every other
  real-data metric at this scale is flat-to-worsening.
- **Real's over-firing continues unabated.** `real400_qonly` macro-F1 = 0.346, `real350_qonly` =
  0.364 — both near the ledger's historic low (200's 0.342). `real400_full` recall hits
  **0.928 ± 0.085** (individual seeds up to 1.000), continuing the full-context-recall-creep Exp 12
  first flagged at 300. Real is now over-firing at every scale ≥ 300, in both input modes.
- **Synthetic q-only macro-F1 stays the most stable metric in the whole ledger**: 0.391 → 0.422 →
  0.424 → 0.401 → 0.425 → **0.441 → 0.422** across all 7 scales — still the least noisy number
  measured, and still clearly better-balanced than real's steady decline (0.389 → 0.348 → 0.342 →
  0.370 → 0.362 → 0.364 → 0.346). This is the most reproducible finding across all 13 experiments.
- Paper-comparison headline holds at a 6th and 7th checkpoint: question-only positive-F1 ≈ **0.62**
  (synthetic) / **0.65** (real), same range as every prior scale.

**What more.** PR-AUC has now been checked at 7 scales with no confirmed monotonic trend on either
source — worth either (a) accepting it's genuinely flat/noisy at this data-scale range and stopping
the search, or (b) a much bigger jump (e.g. 400→800) to see if the effect only shows up past a
scale this pipeline hasn't reached yet. The real-full-context uptick at 350/400 is the more
promising open thread right now — worth checking if it's a couple of dominant seeds or a genuine
shift once another checkpoint lands.

---

## Experiment 14 — All 7 scales × 10 seeds in ONE run, question-only (kernel `qonly-10seed` v1)
*(New notebook `kaggle_qonly/ambiguity_modernbert_qonly.ipynb`, separate kernel so Exp 10–13 stay
reproducible. 14 configs × 10 seeds = 140 trainings, **seed-major** order, 8.52h wall clock.)*

**Goal.** Settle the question six experiments have circled: **is there a scaling trend in PR-AUC, or
not?** Exp 8 said yes, Exp 9/10 walked it back, Exp 11 called it ruled out, Exp 12 revived it
(3 checkpoints monotonic), Exp 13 broke it again. Every one of those readings came from **5 seeds**
spread across **four different kernel runs**, so scale was confounded with run, and the effects being
chased (0.02–0.03) sat below the 5-seed resolution (SEM ≈ 0.013).

This run removes both problems at once: all 7 scales trained **together in a single kernel** (no
cross-run offset possible) at **10 seeds** (SEM ≈ 0.005–0.011). Full-context was dropped — it has
never cleared the position-probe baseline in 7 checkpoints and costs ~55% of the wall clock; that
budget bought the seed count instead.

**Setup.** Same 203-example leakage-free test · base rate 0.38 · 10 seeds · checkpoint by val PR-AUC ·
question-only view only.

| Trained on | PR-AUC | Precision | Recall | F1 | macro-F1 |
|---|---|---|---|---|---|
| Synthetic — 100 | 0.522 ± 0.031 | 0.490 ± 0.016 | 0.768 ± 0.107 | 0.595 ± 0.038 | 0.442 ± 0.048 |
| Synthetic — 150 | 0.525 ± 0.024 | 0.498 ± 0.009 | 0.836 ± 0.067 | 0.624 ± 0.023 | **0.444 ± 0.027** |
| Synthetic — 200 | 0.519 ± 0.018 | 0.496 ± 0.010 | 0.889 ± 0.035 | 0.636 ± 0.009 | 0.411 ± 0.041 |
| Synthetic — 250 | 0.518 ± 0.019 | 0.489 ± 0.005 | 0.892 ± 0.043 | 0.631 ± 0.013 | 0.390 ± 0.027 |
| Synthetic — 300 | 0.529 ± 0.028 | 0.485 ± 0.011 | 0.831 ± 0.074 | 0.611 ± 0.026 | 0.410 ± 0.032 |
| Synthetic — 350 | 0.528 ± 0.015 | 0.491 ± 0.010 | 0.868 ± 0.024 | 0.627 ± 0.012 | 0.410 ± 0.028 |
| Synthetic — 400 | 0.529 ± 0.034 | 0.501 ± 0.015 | 0.860 ± 0.064 | 0.632 ± 0.016 | 0.436 ± 0.054 |
| Real — 100 | 0.529 ± 0.031 | 0.484 ± 0.004 | 0.888 ± 0.059 | 0.626 ± 0.016 | 0.376 ± 0.035 |
| Real — 150 | 0.528 ± 0.030 | 0.492 ± 0.004 | 0.956 ± 0.079 | 0.649 ± 0.023 | 0.355 ± 0.036 |
| Real — 200 | 0.541 ± 0.017 | 0.495 ± 0.006 | 0.967 ± 0.058 | 0.654 ± 0.012 | 0.355 ± 0.046 |
| Real — 250 | **0.542 ± 0.014** | 0.490 ± 0.004 | 0.955 ± 0.043 | 0.648 ± 0.013 | 0.353 ± 0.023 |
| Real — 300 | 0.515 ± 0.020 | 0.491 ± 0.006 | 0.953 ± 0.041 | 0.648 ± 0.014 | 0.359 ± 0.021 |
| Real — 350 | 0.527 ± 0.033 | 0.493 ± 0.008 | 0.916 ± 0.048 | 0.641 ± 0.013 | 0.388 ± 0.040 |
| Real — 400 | 0.530 ± 0.020 | 0.495 ± 0.004 | **0.983 ± 0.029** | **0.658 ± 0.005** | 0.349 ± 0.033 |

Baselines: majority 0.384 · position-probe 0.470. Per-seed values in the toggle below.

<details><summary>Per-seed values, all 10 seeds (all 5 metrics, 14 configs)</summary>

- `syn100_question_only` (seeds [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]):
  - PR-AUC    [0.549, 0.485, 0.485, 0.493, 0.564, 0.572, 0.531, 0.530, 0.512, 0.495]
  - Precision [0.483, 0.464, 0.511, 0.481, 0.467, 0.500, 0.508, 0.504, 0.485, 0.500]
  - Recall    [0.747, 0.773, 0.920, 0.867, 0.840, 0.773, 0.827, 0.760, 0.640, 0.533]
  - F1        [0.586, 0.580, 0.657, 0.619, 0.600, 0.607, 0.629, 0.606, 0.552, 0.516]
  - macro-F1  [0.444, 0.386, 0.446, 0.384, 0.353, 0.472, 0.474, 0.484, 0.476, 0.506]
- `real100_question_only` (seeds [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]):
  - PR-AUC    [0.580, 0.505, 0.508, 0.473, 0.528, 0.507, 0.523, 0.556, 0.542, 0.569]
  - Precision [0.483, 0.488, 0.484, 0.482, 0.481, 0.479, 0.490, 0.481, 0.489, 0.486]
  - Recall    [0.933, 0.840, 0.787, 0.893, 0.827, 0.933, 0.987, 0.840, 0.907, 0.933]
  - F1        [0.636, 0.618, 0.599, 0.626, 0.608, 0.633, 0.655, 0.612, 0.636, 0.639]
  - macro-F1  [0.342, 0.419, 0.430, 0.369, 0.404, 0.329, 0.327, 0.398, 0.384, 0.355]
- `syn150_question_only` (seeds [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]):
  - PR-AUC    [0.499, 0.571, 0.542, 0.507, 0.524, 0.527, 0.499, 0.512, 0.558, 0.507]
  - Precision [0.500, 0.492, 0.500, 0.496, 0.511, 0.484, 0.495, 0.516, 0.488, 0.500]
  - Recall    [0.893, 0.813, 0.947, 0.800, 0.920, 0.800, 0.733, 0.867, 0.840, 0.747]
  - F1        [0.641, 0.613, 0.654, 0.612, 0.657, 0.603, 0.591, 0.647, 0.618, 0.599]
  - macro-F1  [0.426, 0.440, 0.396, 0.454, 0.446, 0.425, 0.474, 0.479, 0.419, 0.479]
- `real150_question_only` (seeds [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]):
  - PR-AUC    [0.548, 0.530, 0.568, 0.472, 0.568, 0.510, 0.555, 0.497, 0.530, 0.506]
  - Precision [0.483, 0.493, 0.493, 0.493, 0.493, 0.497, 0.493, 0.497, 0.485, 0.493]
  - Recall    [0.747, 0.987, 1.000, 1.000, 1.000, 0.947, 1.000, 1.000, 0.880, 1.000]
  - F1        [0.586, 0.658, 0.661, 0.661, 0.661, 0.651, 0.661, 0.664, 0.626, 0.661]
  - macro-F1  [0.444, 0.342, 0.330, 0.330, 0.330, 0.384, 0.330, 0.345, 0.388, 0.330]
- `syn200_question_only` (seeds [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]):
  - PR-AUC    [0.513, 0.526, 0.544, 0.532, 0.502, 0.501, 0.527, 0.516, 0.489, 0.545]
  - Precision [0.496, 0.507, 0.516, 0.493, 0.489, 0.489, 0.489, 0.486, 0.486, 0.504]
  - Recall    [0.853, 0.920, 0.853, 0.907, 0.893, 0.867, 0.867, 0.920, 0.960, 0.853]
  - F1        [0.627, 0.654, 0.643, 0.638, 0.632, 0.625, 0.625, 0.636, 0.646, 0.634]
  - macro-F1  [0.434, 0.435, 0.484, 0.396, 0.392, 0.406, 0.406, 0.364, 0.335, 0.454]
- `real200_question_only` (seeds [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]):
  - PR-AUC    [0.508, 0.532, 0.549, 0.547, 0.556, 0.532, 0.535, 0.532, 0.578, 0.542]
  - Precision [0.493, 0.493, 0.508, 0.493, 0.493, 0.486, 0.490, 0.500, 0.490, 0.497]
  - Recall    [1.000, 1.000, 0.800, 1.000, 1.000, 0.947, 0.987, 0.973, 0.987, 0.973]
  - F1        [0.661, 0.661, 0.622, 0.661, 0.661, 0.643, 0.655, 0.661, 0.655, 0.658]
  - macro-F1  [0.330, 0.330, 0.482, 0.330, 0.330, 0.345, 0.327, 0.379, 0.327, 0.365]
- `syn250_question_only` (seeds [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]):
  - PR-AUC    [0.548, 0.488, 0.524, 0.542, 0.490, 0.511, 0.526, 0.533, 0.515, 0.508]
  - Precision [0.493, 0.488, 0.485, 0.486, 0.493, 0.500, 0.485, 0.489, 0.481, 0.486]
  - Recall    [0.893, 0.840, 0.853, 0.907, 1.000, 0.880, 0.880, 0.907, 0.853, 0.907]
  - F1        [0.635, 0.618, 0.618, 0.633, 0.661, 0.638, 0.626, 0.636, 0.615, 0.633]
  - macro-F1  [0.404, 0.419, 0.402, 0.372, 0.330, 0.432, 0.388, 0.384, 0.391, 0.372]
- `real250_question_only` (seeds [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]):
  - PR-AUC    [0.515, 0.545, 0.544, 0.535, 0.517, 0.548, 0.550, 0.556, 0.552, 0.556]
  - Precision [0.493, 0.490, 0.493, 0.485, 0.490, 0.482, 0.493, 0.490, 0.493, 0.493]
  - Recall    [1.000, 0.973, 1.000, 0.880, 0.960, 0.880, 0.920, 0.987, 0.987, 0.960]
  - F1        [0.661, 0.652, 0.661, 0.626, 0.649, 0.623, 0.642, 0.655, 0.658, 0.652]
  - macro-F1  [0.330, 0.338, 0.330, 0.388, 0.349, 0.377, 0.388, 0.327, 0.342, 0.362]
- `syn300_question_only` (seeds [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]):
  - PR-AUC    [0.549, 0.546, 0.541, 0.527, 0.532, 0.511, 0.496, 0.563, 0.555, 0.469]
  - Precision [0.483, 0.479, 0.496, 0.496, 0.491, 0.467, 0.481, 0.500, 0.489, 0.467]
  - Recall    [0.773, 0.760, 0.907, 0.907, 0.693, 0.760, 0.867, 0.920, 0.867, 0.853]
  - F1        [0.595, 0.588, 0.642, 0.642, 0.575, 0.579, 0.619, 0.648, 0.625, 0.604]
  - macro-F1  [0.435, 0.430, 0.408, 0.408, 0.474, 0.401, 0.384, 0.412, 0.406, 0.345]
- `real300_question_only` (seeds [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]):
  - PR-AUC    [0.522, 0.530, 0.513, 0.504, 0.512, 0.556, 0.492, 0.532, 0.484, 0.503]
  - Precision [0.490, 0.493, 0.493, 0.490, 0.490, 0.489, 0.497, 0.493, 0.478, 0.500]
  - Recall    [0.960, 0.973, 1.000, 0.973, 0.973, 0.907, 0.973, 0.973, 0.853, 0.947]
  - F1        [0.649, 0.655, 0.661, 0.652, 0.652, 0.636, 0.658, 0.655, 0.612, 0.654]
  - macro-F1  [0.349, 0.352, 0.330, 0.338, 0.338, 0.384, 0.365, 0.352, 0.380, 0.396]
- `syn350_question_only` (seeds [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]):
  - PR-AUC    [0.537, 0.547, 0.533, 0.545, 0.492, 0.518, 0.518, 0.531, 0.526, 0.536]
  - Precision [0.508, 0.482, 0.486, 0.473, 0.493, 0.489, 0.489, 0.485, 0.508, 0.496]
  - Recall    [0.853, 0.893, 0.893, 0.813, 0.880, 0.853, 0.880, 0.853, 0.893, 0.867]
  - F1        [0.637, 0.626, 0.629, 0.598, 0.632, 0.621, 0.629, 0.618, 0.647, 0.631]
  - macro-F1  [0.464, 0.369, 0.380, 0.389, 0.411, 0.413, 0.399, 0.402, 0.447, 0.428]
- `real350_question_only` (seeds [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]):
  - PR-AUC    [0.510, 0.487, 0.534, 0.547, 0.567, 0.523, 0.487, 0.565, 0.568, 0.479]
  - Precision [0.500, 0.485, 0.493, 0.493, 0.490, 0.493, 0.486, 0.497, 0.486, 0.512]
  - Recall    [0.853, 0.867, 0.987, 0.880, 0.947, 1.000, 0.907, 0.947, 0.893, 0.880]
  - F1        [0.631, 0.622, 0.658, 0.632, 0.645, 0.661, 0.633, 0.651, 0.629, 0.647]
  - macro-F1  [0.444, 0.395, 0.342, 0.411, 0.358, 0.330, 0.372, 0.384, 0.380, 0.464]
- `syn400_question_only` (seeds [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]):
  - PR-AUC    [0.567, 0.462, 0.523, 0.565, 0.564, 0.527, 0.474, 0.534, 0.546, 0.527]
  - Precision [0.520, 0.493, 0.493, 0.496, 0.489, 0.484, 0.504, 0.514, 0.489, 0.531]
  - Recall    [0.880, 0.893, 0.987, 0.853, 0.893, 0.813, 0.867, 0.733, 0.880, 0.800]
  - F1        [0.653, 0.635, 0.658, 0.627, 0.632, 0.607, 0.637, 0.604, 0.629, 0.638]
  - macro-F1  [0.484, 0.404, 0.342, 0.434, 0.392, 0.420, 0.449, 0.507, 0.399, 0.526]
- `real400_question_only` (seeds [42, 43, 44, 45, 46, 47, 48, 49, 50, 51]):
  - PR-AUC    [0.546, 0.530, 0.504, 0.516, 0.525, 0.565, 0.534, 0.522, 0.556, 0.503]
  - Precision [0.493, 0.500, 0.490, 0.497, 0.493, 0.493, 0.493, 0.504, 0.493, 0.493]
  - Recall    [1.000, 0.933, 0.973, 1.000, 1.000, 1.000, 1.000, 0.920, 1.000, 1.000]
  - F1        [0.661, 0.651, 0.652, 0.664, 0.661, 0.661, 0.661, 0.651, 0.661, 0.661]
  - macro-F1  [0.330, 0.404, 0.338, 0.345, 0.330, 0.330, 0.330, 0.423, 0.330, 0.330]

</details>

**Inference.**

- **The scaling curve is flat. This is now settled, not "not yet robust."** Regressing per-seed
  PR-AUC on log10(training size) across all 7 scales: synthetic slope **+0.013 per 10× data
  (p=0.43)**, real slope **−0.006 (p=0.69)** — both indistinguishable from zero. The paired
  largest-vs-smallest test is a coin flip: synthetic 400−100 = +0.007 (p=0.56, **6/10** seeds
  positive), real +0.001 (p=0.91, **5/10** seeds positive). Across a **3.7× range of training data**
  (511 → 1915 synthetic examples) nothing moves.
- **Every previously reported “trend” was seed noise.** Synthetic q-only PR-AUC across the 7 scales
  spread **0.050** in the old 5-seed/multi-run data (0.508–0.558) and only **0.011** here
  (0.518–0.529) — a **4.7× collapse**. Exp 12's celebrated 0.558 peak at scale 300 re-measures as
  0.529; Exp 8's 0.508 low at 100 re-measures as 0.522. The apparent curve was an artifact of
  estimating each point from only 5 seeds.
- **It was the seed count, not the run structure.** Worth being precise, because this run changed two
  things at once. The old-vs-new differences show **no systematic per-kernel offset** (v17's two
  configs moved −0.019/−0.029 for synthetic but −0.001/−0.001 for real; v18's moved +0.008/−0.022
  and −0.015/+0.032) — consistent with the earlier pooled finding that within-run and between-run
  adjacent-scale deltas were the same magnitude (0.0202 vs 0.0226). Training in one kernel removed a
  **potential** confound and was the right design, but the variance reduction came from doubling
  seeds. Real's spread fell only 1.6× (0.045 → 0.027) versus synthetic's 4.7×, which is what you
  expect from noise averaging rather than a systematic offset being removed.
- **The synthetic-vs-real balance gap is the one real, large effect — and it is now strongly
  significant.** Paired by seed within each scale, synthetic beats real on **macro-F1 at all 7
  scales** (+0.022 to +0.088; p<0.01 at 6 of 7, p<0.001 at 3) and real over-fires on **recall at all
  7 scales** (real higher by 0.048–0.123, every one significant). Real question-only recall reaches
  **0.983 ± 0.029** at scale 400 while its macro-F1 sits at 0.349 — the "always predict ambiguous"
  failure mode, confirmed with 10 seeds at every scale rather than inferred from scattered 5-seed runs.
  Bluntest version of the same fact: counting individual seeds that hit **exactly 1.000 recall**,
  real does it **21 times** across the 70 runs (7/10 seeds at scale 400, 6/10 at 150) versus
  **once** for synthetic — real regularly converges to labelling every test turn ambiguous.
- **PR-AUC synthetic vs real is essentially tied.** Only scales 200 and 250 differ significantly
  (real ahead by ~0.022), and with 7 comparisons that is what multiple testing produces — no pattern,
  and it reverses in sign at 300/350. The honest statement is that the two training sources rank
  ambiguous turns equally well; they differ in *calibration/balance*, not ranking.
- **There is real content signal — it just does not grow.** Every one of the 14 configs (0.515–0.542)
  clears both the majority baseline (0.384) and the position-probe ceiling (0.470). The model is
  learning something beyond turn-counting; more of this data simply does not add to it.
- **Runtime model validated.** Predicted 8.53h from the v18 per-config timings; actual **8.52h**
  (140/140, no early stop). The wall-clock guard never fired.

**What more.** The flat curve closes the "scale up and PR-AUC improves" thesis at this data range —
going 400 → 800 stories is unlikely to be worth the pipeline time on this evidence, and the honest
framing for a writeup is a **power analysis plus a null result**, not a scaling curve. The live
threads are now: (a) the balance gap — *why* does real over-fire and synthetic not, and does that
make synthetic the better training source despite tied PR-AUC? (b) the test set: 203 examples / 78
positives is small enough that it, not the training data, may be the binding constraint on
resolution — worth quantifying before spending more GPU time on training-side scale.

---

## Experiment 15 — Volume-matched synthetic, both input modes (kernel `volume-matched` v1)
*(New notebook `kaggle_matched/`, separate kernel so Exp 10–14 stay reproducible. 14 configs
(7 scales × {full-context, question-only}) × 5 seeds = 70 trainings, 2.51h.)*

**Goal.** Close an unexcluded confound Exp 14 left open. Synthetic and real are matched on
*stories* at every scale, not *examples* — at scale 400 both draw from the same 314 working
stories, but synthetic yields 1938/1915 (full/qonly) training examples while real yields only
817/575, a ~3.3× volume advantage that holds at every scale. Does synthetic's PR-AUC edge and
better balance survive once that advantage is removed, or was "synthetic ≥ real" partly a volume
effect?

**Setup.** Same 203-example test · base rate 0.38 · 5 seeds · checkpoint by val PR-AUC. For each
(scale, input mode), synthetic's train set is subsampled down to **real's own example count in
that exact mode** (full-context target = real's raw count; question-only target = real's own
deduplicated count — these are different populations, matched independently). Subsampling is a
**diversified round-robin by story**, not a cutoff: shuffle story order and each story's own
example order (seeded), then take one example per story per pass until the target is hit — every
story with any examples contributes before any story contributes a second. Verified offline before
running: at scale 400 this touches all 283/283 available stories vs 166/283 for a naive
`rows[:575]` cutoff. Val is deliberately **not** volume-matched (only train — what the model
gradient-updates on — is controlled). Real and full-volume synthetic are **not retrained**; both
already have trustworthy 5-seed numbers in Exp 10–13, reused directly below.

**Three-way comparison, question-only** (the mode carrying every prior balance/recall finding):

| Scale | Row | PR-AUC | Precision | Recall | F1 | macro-F1 |
|---|---|---|---|---|---|---|
| 100 | syn (full-vol) | 0.508 | 0.484 | 0.864 | 0.620 | 0.391 |
| 100 | **synMATCHED** | 0.392 | 0.383 | 0.546 | 0.427 | **0.453** |
| 100 | real | 0.508 | 0.491 | **0.904** | 0.636 | 0.389 |
| 150 | syn (full-vol) | 0.530 | 0.494 | 0.848 | 0.623 | 0.422 |
| 150 | **synMATCHED** | 0.398 | 0.380 | 0.851 | 0.524 | 0.361 |
| 150 | real | 0.522 | 0.493 | **0.973** | 0.654 | 0.348 |
| 200 | syn (full-vol) | 0.509 | 0.497 | 0.869 | 0.632 | 0.424 |
| 200 | **synMATCHED** | 0.409 | 0.387 | 0.572 | 0.435 | **0.447** |
| 200 | real | 0.513 | 0.492 | **0.976** | 0.654 | 0.342 |
| 250 | syn (full-vol) | 0.538 | 0.486 | 0.861 | 0.622 | 0.401 |
| 250 | **synMATCHED** | 0.399 | 0.380 | 0.790 | 0.513 | 0.402 |
| 250 | real | 0.542 | 0.498 | **0.968** | 0.658 | 0.370 |
| 300 | syn (full-vol) | 0.558 | 0.491 | 0.835 | 0.618 | 0.425 |
| 300 | **synMATCHED** | 0.400 | 0.394 | 0.813 | 0.531 | **0.429** |
| 300 | real | 0.516 | 0.491 | **0.944** | 0.645 | 0.362 |
| 350 | syn (full-vol) | 0.520 | 0.496 | 0.824 | 0.616 | 0.441 |
| 350 | **synMATCHED** | 0.407 | 0.389 | 0.872 | 0.537 | 0.379 |
| 350 | real | 0.542 | 0.488 | **0.928** | 0.639 | 0.364 |
| 400 | syn (full-vol) | 0.551 | 0.492 | 0.848 | 0.622 | 0.422 |
| 400 | **synMATCHED** | 0.413 | 0.391 | 0.846 | 0.533 | **0.396** |
| 400 | real | 0.498 | 0.491 | **0.965** | 0.650 | 0.346 |

The full per-scale full-context table and the per-seed values were recorded in the run's result file (not included in this repo).

**Paired significance tests** (seed values 42–46 shared across all three sources — paired where
Exp 10–13 recorded per-seed values for the metric, Welch/unpaired where they didn't, i.e. scales
100/150 macro-F1 only, marked below):

| Comparison | Scales significant (p<0.05) | Direction |
|---|---|---|
| synMATCHED PR-AUC vs syn full-volume | **7/7**, all p<0.0001 | matched always **lower** — the volume cut costs 0.10–0.16 PR-AUC at every scale |
| synMATCHED PR-AUC vs real | **7/7**, all p<0.001 | matched always **lower** — once volume is equal, **real wins PR-AUC** |
| synMATCHED recall vs real | 6/7 (all but 350) | matched always **lower** — direction never flips |
| synMATCHED macro-F1 vs real | 3/7 (100*, 200***, 300**) | matched always **higher** (7/7 same sign; binomial p≈0.008 for that alone), but weaker at n=5 |

**Inference.**
- **The balance/recall gap does NOT come from volume — it survives at every scale, in both
  directions.** `synMATCHED` macro-F1 beats real's at all 7 scales (weaker significance than Exp 14's
  10-seed test, as expected at n=5, but the sign never flips — P(7/7 by chance) ≈ 0.008) and
  `synMATCHED` recall stays below real's at all 7 scales, 6 of them significant. Cutting synthetic
  down to real's exact example count did not make it start over-firing "ambiguous" like real does.
  This directly answers the question this experiment was built to ask: **volume is not the
  explanation for the synthetic-vs-real balance gap.**
- **But volume WAS the explanation for synthetic's PR-AUC advantage — and this reverses a "robust"
  finding.** `synMATCHED` PR-AUC drops 0.10–0.16 below full-volume synthetic at every scale
  (p<0.0001, 7/7), and once matched, **real's PR-AUC is higher than matched-synthetic's at every
  scale** (p<0.001, 7/7). The cross-experiment synthesis's item 2, "Synthetic ≥ real," was
  established entirely through PR-AUC comparisons at *unequal* volume (synthetic always had ~3.3×
  more examples). At equal volume, real ranks better. The "synthetic ≥ real" claim needs to be
  read as "synthetic's *pipeline scale advantage* beats real," not "synthetic data is intrinsically
  better content" — those are different claims this experiment now separates.
- **Two axes, two different answers — this is the real headline.** Ranking quality (PR-AUC) is a
  volume story: more examples produce a better ranker, and real's smaller pool is a real
  disadvantage there. Calibration/balance (macro-F1, recall) is not a volume story: it survives
  exact volume-matching, so it must trace to something about the two sources' *content* — plausibly
  connected to `QONLY_DEDUP_LABEL_COLLAPSE.md` (not included in this repo)'s finding that ~23% of real's question-only training
  labels are forced positive by a text-collision artifact, at every scale, which would produce
  exactly this pattern (a volume-independent, per-example-percentage bias toward "ambiguous") without
  needing any additional theory.
- **Full-context shows no consistent pattern either direction** (`synMATCHED` beats real's macro-F1 at
  4/7 scales, loses at 3/7, no significant PR-AUC story) — consistent with full-context being weak
  and noisy for both sources at every scale checked so far; volume-matching doesn't reveal a clean
  effect here because there isn't a clean effect to begin with in this mode.

**What more.** The PR-AUC finding deserves emphasis in any future headline framing: "our synthetic
pipeline scales to more examples than manually-annotated real data, and that scale currently drives
its PR-AUC edge" is a *stronger*, more honest claim than "synthetic content ranks better than real
content" — and it's a genuinely good one (it's the entire point of a scalable synthesis pipeline).
The balance-gap survival, combined with the dedup-collapse finding, makes fixing
`QONLY_DEDUP_LABEL_COLLAPSE.md` (not included in this repo) a more urgent next step than it looked before this experiment — it's
now a plausible causal candidate for the ledger's most robust finding, not just a data-quality
footnote.

---

## Experiment 16 — Matched real-vs-synthetic, one dialogue per story (kernel `qonly-matched` v1)
*(New spec `matched_setup.md`, new builders `build_qonly_test.py` / `build_qonly_pools.py`,
new notebook `notebooks/qonly/`. 14 configs (7 scales × {real, syn}) × 5 seeds = 70 trainings,
2.43h. **`convert_data.py` and its whole dependent builder chain were forbidden** — everything
rebuilt from scratch.)*

**Goal.** Exp 15 matched synthetic to real on *example count*. This matches them at the
**dialogue** level instead, on the author's own spec: for each story in the pool, draw **exactly one
dialogue per source per seed** and emit one example per user turn. Question-only only. Also replaces
the test set: instead of 1 row per entry, take **every dialogue of the 82 non-temporal
ambiguity-marked stories** (pool A) and collapse to one example per `(story, question text)`.

**Setup.** **Rebuilt** 356-example test · base rate **0.211** · 5 seeds (42–46) · checkpoint by val
PR-AUC · threshold tuned on val then frozen. Test from `coqa_abg_test.json`, pool A, Exp 8–15
quality filter applied (217 entries → 203 kept; 6 `single_branch`, 8 `unknown_answer`), expanded to
488 user-turn rows, collapsed by **Max** to 356 examples / 75 positive. Training pools hold *every*
candidate dialogue (real 820 rows / 367 dialogues; synthetic 2,197 rows / 846 dialogues, both over
312 stories); the notebook draws one dialogue per story per seed, so **train positives always equal
the train story count**. Val is a per-seed story-level 10% holdout, identical for both sources at
each seed. 5 real candidates whose target question repeats their own history text were dropped
(`DUP_SKIP`) — the only genuine label conflict on the training side.

| Row | stories | n_train | n_val | PR-AUC | macro-F1 | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| **majority (0)** | – | – | – | 0.211 | **0.441** | 0.000 | 0.000 | 0.000 |
| **real100** | 82 | 165 | 17 | 0.229±0.014 | 0.319±0.106 | 0.210±0.008 | 0.771±0.166 | 0.327±0.011 |
| **syn100** | 82 | 189 | 24 | 0.226±0.018 | 0.328±0.124 | 0.218±0.011 | 0.757±0.284 | 0.325±0.040 |
| **real150** | 126 | 250 | 28 | 0.236±0.019 | 0.289±0.131 | 0.214±0.008 | 0.824±0.221 | 0.334±0.017 |
| **syn150** | 126 | 286 | 35 | 0.260±0.027 | 0.259±0.070 | 0.214±0.005 | 0.912±0.101 | 0.346±0.012 |
| **real200** | 167 | 332 | 37 | 0.228±0.005 | 0.224±0.040 | 0.209±0.007 | 0.933±0.069 | 0.342±0.013 |
| **syn200** | 167 | 377 | 45 | 0.241±0.042 | 0.355±0.090 | 0.213±0.008 | 0.725±0.246 | 0.323±0.042 |
| **real250** | 209 | 417 | 46 | 0.214±0.012 | 0.231±0.064 | 0.212±0.002 | 0.941±0.084 | 0.346±0.006 |
| **syn250** | 209 | 471 | 57 | **0.280±0.028** | 0.337±0.043 | 0.219±0.007 | 0.829±0.057 | 0.346±0.010 |
| **real300** | 250 | 499 | 56 | 0.237±0.012 | 0.205±0.035 | 0.209±0.005 | 0.952±0.064 | 0.342±0.011 |
| **syn300** | 250 | 568 | 67 | 0.258±0.031 | **0.364±0.082** | **0.226±0.015** | 0.805±0.096 | 0.351±0.016 |
| **real350** | 282 | 563 | 62 | 0.236±0.015 | 0.277±0.059 | 0.208±0.004 | 0.851±0.090 | 0.334±0.010 |
| **syn350** | 282 | 645 | 76 | 0.277±0.020 | 0.330±0.051 | 0.223±0.011 | 0.867±0.065 | **0.354±0.015** |
| **real400** | 312 | 624 | 69 | 0.242±0.012 | 0.187±0.018 | 0.210±0.001 | **0.981±0.015** | 0.346±0.002 |
| **syn400** | 312 | 720 | 83 | 0.272±0.022 | 0.290±0.068 | 0.219±0.005 | 0.907±0.058 | 0.353±0.004 |

**Synthetic minus real, per scale:**

| Scale | PR-AUC | macro-F1 | Precision | Recall | F1 |
|---|---|---|---|---|---|
| 100 | -0.003 | +0.009 | +0.008 | -0.013 | -0.002 |
| 150 | +0.024 | -0.029 | -0.000 | +0.088 | +0.012 |
| 200 | +0.013 | +0.131 | +0.004 | -0.208 | -0.019 |
| 250 | +0.066 | +0.106 | +0.006 | -0.112 | -0.000 |
| 300 | +0.021 | +0.158 | +0.017 | -0.147 | +0.009 |
| 350 | +0.041 | +0.053 | +0.015 | +0.016 | +0.020 |
| 400 | +0.030 | +0.103 | +0.009 | -0.075 | +0.007 |
| **syn wins / 7** | **6** | **6** | **6** | **2** | **4** |

<details><summary>Per-seed values (5 seeds × 14 configs, incl. tuned thresholds)</summary>

**Scale 100**
- `real100`: pr-auc [0.2113, 0.2163, 0.2395, 0.2408, 0.2372], macro-f1 [0.1819, 0.3419, 0.2739, 0.3258, 0.472], precision [0.208, 0.2045, 0.2045, 0.2085, 0.2241], recall [0.9733, 0.7333, 0.84, 0.7867, 0.52], f1 [0.3427, 0.3198, 0.329, 0.3296, 0.3133]
- `syn100`: pr-auc [0.2335, 0.2022, 0.2379, 0.2135, 0.2445], macro-f1 [0.2821, 0.1971, 0.5167, 0.264, 0.3807], precision [0.2104, 0.2104, 0.236, 0.2185, 0.2143], recall [0.8667, 0.9733, 0.28, 0.9467, 0.72], f1 [0.3385, 0.346, 0.2561, 0.355, 0.3303]
- `real100` thr: [0.474, 0.645, 0.172, 0.48, 0.428] · `syn100` thr: [0.397, 0.746, 0.603, 0.601, 0.241]

**Scale 150**
- `real150`: pr-auc [0.2112, 0.246, 0.223, 0.24, 0.2589], macro-f1 [0.2202, 0.1971, 0.1857, 0.3481, 0.4919], precision [0.2083, 0.2104, 0.2086, 0.2145, 0.2282], recall [0.9333, 0.9733, 0.9733, 0.7867, 0.4533], f1 [0.3406, 0.346, 0.3435, 0.3371, 0.3036]
- `syn150`: pr-auc [0.2155, 0.2878, 0.2672, 0.2682, 0.2609], macro-f1 [0.3632, 0.2245, 0.2281, 0.2945, 0.1857], precision [0.2107, 0.213, 0.2136, 0.2229, 0.2086], recall [0.7333, 0.96, 0.96, 0.9333, 0.9733], f1 [0.3274, 0.3487, 0.3495, 0.3599, 0.3435]
- `real150` thr: [0.203, 0.321, 0.464, 0.336, 0.638] · `syn150` thr: [0.455, 0.457, 0.44, 0.402, 0.33]

**Scale 200**
- `real200`: pr-auc [0.2351, 0.2313, 0.2238, 0.228, 0.2225], macro-f1 [0.2596, 0.174, 0.2532, 0.1877, 0.2442], precision [0.2195, 0.2107, 0.2044, 0.2108, 0.2006], recall [0.96, 1.0, 0.8667, 0.9867, 0.8533], f1 [0.3573, 0.348, 0.3308, 0.3474, 0.3249]
- `syn200`: pr-auc [0.2716, 0.227, 0.2188, 0.1921, 0.2958], macro-f1 [0.3253, 0.4903, 0.383, 0.2469, 0.3301], precision [0.2165, 0.2087, 0.2066, 0.2092, 0.2256], recall [0.84, 0.32, 0.6667, 0.9067, 0.8933], f1 [0.3443, 0.2526, 0.3155, 0.34, 0.3602]
- `real200` thr: [0.563, 0.524, 0.674, 0.239, 0.471] · `syn200` thr: [0.247, 0.379, 0.43, 0.293, 0.469]

**Scale 250**
- `real250`: pr-auc [0.2082, 0.2279, 0.2212, 0.1966, 0.2141], macro-f1 [0.1935, 0.2009, 0.3314, 0.2549, 0.174], precision [0.2137, 0.211, 0.212, 0.2147, 0.2107], recall [1.0, 0.9733, 0.8, 0.9333, 1.0], f1 [0.3521, 0.3468, 0.3352, 0.3491, 0.348]
- `syn250`: pr-auc [0.2946, 0.2528, 0.3077, 0.2986, 0.2458], macro-f1 [0.3245, 0.3197, 0.4015, 0.3539, 0.2858], precision [0.2222, 0.2131, 0.2236, 0.2261, 0.2092], recall [0.88, 0.8267, 0.7333, 0.8533, 0.8533], f1 [0.3548, 0.3388, 0.3427, 0.3575, 0.336]
- `real250` thr: [0.491, 0.469, 0.641, 0.308, 0.198] · `syn250` thr: [0.652, 0.52, 0.831, 0.557, 0.538]

**Scale 300**
- `real300`: pr-auc [0.2215, 0.2536, 0.2438, 0.2389, 0.2296], macro-f1 [0.2613, 0.2046, 0.2067, 0.174, 0.1799], precision [0.2019, 0.2116, 0.2139, 0.2107, 0.2057], recall [0.84, 0.9733, 0.9867, 1.0, 0.96], f1 [0.3256, 0.3476, 0.3515, 0.348, 0.3388]
- `syn300`: pr-auc [0.206, 0.2543, 0.2701, 0.2862, 0.2741], macro-f1 [0.3174, 0.2538, 0.4344, 0.3624, 0.4507], precision [0.2042, 0.2165, 0.2383, 0.2286, 0.2398], recall [0.7733, 0.9467, 0.7467, 0.8533, 0.7067], f1 [0.3231, 0.3524, 0.3613, 0.3606, 0.3581]
- `real300` thr: [0.419, 0.493, 0.884, 0.445, 0.65] · `syn300` thr: [0.279, 0.273, 0.844, 0.426, 0.762]

**Scale 350**
- `real350`: pr-auc [0.2596, 0.2407, 0.2233, 0.2314, 0.2252], macro-f1 [0.1895, 0.3496, 0.2605, 0.2883, 0.2986], precision [0.2092, 0.2045, 0.2038, 0.2117, 0.21], recall [0.9733, 0.72, 0.8533, 0.8667, 0.84], f1 [0.3443, 0.3186, 0.329, 0.3403, 0.336]
- `syn350`: pr-auc [0.2883, 0.2417, 0.2843, 0.2885, 0.2825], macro-f1 [0.3233, 0.2678, 0.3012, 0.3621, 0.3977], precision [0.2277, 0.2114, 0.2126, 0.2361, 0.2262], recall [0.92, 0.8933, 0.8533, 0.9067, 0.76], f1 [0.3651, 0.3418, 0.3404, 0.3747, 0.3486]
- `real350` thr: [0.172, 0.472, 0.264, 0.41, 0.49] · `syn350` thr: [0.187, 0.53, 0.388, 0.509, 0.679]

**Scale 400**
- `real400`: pr-auc [0.2376, 0.2552, 0.2491, 0.2439, 0.2241], macro-f1 [0.176, 0.21, 0.174, 0.1721, 0.2046], precision [0.209, 0.2105, 0.2107, 0.2085, 0.2116], recall [0.9867, 0.96, 1.0, 0.9867, 0.9733], f1 [0.345, 0.3453, 0.348, 0.3442, 0.3476]
- `syn400`: pr-auc [0.2372, 0.2976, 0.2681, 0.282, 0.2743], macro-f1 [0.174, 0.3511, 0.3058, 0.3089, 0.3115], precision [0.2107, 0.2234, 0.2197, 0.2204, 0.223], recall [1.0, 0.84, 0.8933, 0.8933, 0.9067], f1 [0.348, 0.3529, 0.3526, 0.3536, 0.3579]
- `real400` thr: [0.536, 0.683, 0.376, 0.47, 0.28] · `syn400` thr: [0.486, 0.313, 0.222, 0.563, 0.267]
</details>

**Inference.**
- **The experiment is degenerate on four of five metrics, and that is the headline.** Every trained
  model **loses to the majority baseline on macro-F1** (best trained row `syn300` 0.364 vs baseline
  **0.441**; worst `real400` **0.187**). Precision sits at 0.208–0.226 in all 14 rows against a test
  base rate of 0.211 — i.e. **exactly the prior**, which is the signature of a classifier firing
  near-indiscriminately. Recall is 0.725–0.981 to match. PR-AUC clears the 0.211 floor only barely
  (0.214–0.280).
- **Cause: a val/test prior mismatch baked into the construction, not a bug.** Every sampled
  dialogue contributes exactly one positive plus its 1–2 history negatives, pinning train/val at
  **39–45% positive**; the Max-collapsed test set sits at **21.1%**. Tuning positive-F1 on val
  therefore selects a threshold far too low for test. The tuned thresholds scatter 0.17–0.88 across
  seeds with no pattern, fitted on only **17–83 val rows**. The `matched_setup.md` plan
  predicted this shift and asserted "class weighting and the val-tuned threshold absorb it" — that
  was **wrong**; they amplify it. All 70 runs' invariant asserts passed, so the data is exactly as
  specified: the *design* is what fails, not the implementation.
- **PR-AUC is the one trustworthy column, and on it synthetic wins.** Being threshold-free, PR-AUC is
  immune to the prior mismatch. Synthetic beats real at **6/7 scales** (only scale 100 reverses, by
  0.003), by +0.013 to +0.066. So at equal *dialogue* count, synthetic ranks ambiguous turns better
  than real — the **opposite direction to Exp 15**, where at equal *example* count real won PR-AUC
  7/7 (p<0.001). The two experiments match different things and disagree; neither is wrong, but
  "which matching is the fair one" is now an open question rather than a settled one.
- **Real's over-firing gets monotonically worse with scale — the cleanest signal in the run.**
  Real recall climbs 0.771 → 0.824 → 0.933 → 0.941 → 0.952 → 0.851 → **0.981** while its macro-F1
  falls 0.319 → 0.289 → 0.224 → 0.231 → 0.205 → 0.277 → **0.187**. More real data makes the
  "everything is ambiguous" failure *stronger*, and `real400` is the worst macro-F1 in the table.
  This is the same real-side balance pathology Exp 11–15 recorded, now sharper — and it shows up
  here even though this test set and this construction are both new, which makes it the most
  source-robust finding in the ledger.
- **No scaling trend for either source.** Real 0.229 → 0.242 PR-AUC across a 3.8× data increase;
  synthetic 0.226 → 0.272 with a mid-range peak at 250 (0.280) rather than a climb. Consistent with
  Exp 14's flat-curve result on a completely different test set and construction.
- **Data volume is ~10× smaller than Exp 10–15** (165–720 train rows vs ~1,900), which is a direct
  consequence of one-dialogue-per-story matching. Seed spread is correspondingly large
  (`real100` macro-F1 0.182–0.472; `syn100` recall 0.280–0.973).

**What more.** The thresholded metrics are recoverable without new training **if** per-example test
probabilities are saved — pick the threshold to match test's 21.1% prior (or report at a
prior-corrected operating point) instead of maximising val F1. The notebook currently saves only
summary metrics, so this needs one short re-run, not a redesign. That single change would make all
five metrics usable and is the cheapest next step. Until then this experiment supports exactly two
claims: synthetic ranks better at equal dialogue count (PR-AUC, 6/7), and real's over-firing worsens
with scale. The Exp 15 vs Exp 16 PR-AUC disagreement (example-matched → real wins; dialogue-matched
→ synthetic wins) should be resolved before either is used in a headline.

---

## Experiment 17 — Entirety test + test-recipe val (kernel `qonly-matched` v2)
*(Same spec file as Exp 16, "Revision for Exp 17". 14 configs × 5 seeds = 70 trainings, 2.37h,
zero errors, every invariant assert passed.)*

**Goal.** Fix the two defects Exp 16 exposed, without touching the training construction.
(a) **Test takes the entirety of user turns present in `coqa_abg_test.json`** — Exp 16 used only
history + target questions and ignored `clarification_turn.answers[].clr_ans`, which is a genuine
user turn (the reply to the clarification). (b) **Val is rebuilt with the test recipe** — Exp 16
carved val from the sampled training dialogue, so val sat at 44% positive against a 21% test and
the val-tuned threshold over-fired on everything.

**Setup.** Test = 522 examples / 75 positive / **14.4%** / 78 stories (658 raw rows: 285 history +
203 target + **170 `clr_ans`**, Max-collapsed on `(story_id, question text)`). `clarification_turn_2`
is **excluded** — it is an alternative wording of the same clarification off the same target turn,
sometimes word-for-word identical, not a second hop. **No curation**: every `clr_ans` is labelled 0,
including bare "Yes"/"No". Val stories remain a seeded 10% of `P` shared by both arms, but the rows
now come from per-source val pools built with the test recipe (real 1,949 rows / 13.5% pos; syn
4,119 rows / 20.7% pos, branch replies included recursively). **Training is byte-identical to
Exp 16** — one sampled dialogue per story, no branch replies, pools still 820 / 2,197 rows.
Verified: **0** `clr_ans` texts collide with a history or target turn, so 0 new label conflicts.

| Row | stories | n_train | n_val | PR-AUC | macro-F1 | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| **majority (0)** | – | – | – | 0.144 | **0.461** | 0.000 | 0.000 | 0.000 |
| **real100** | 82 | 165 | 42 | 0.153±0.004 | 0.409±0.097 | 0.137±0.012 | 0.448±0.299 | 0.195±0.054 |
| **syn100** | 82 | 189 | 156 | 0.151±0.013 | 0.414±0.113 | 0.148±0.017 | 0.475±0.265 | 0.213±0.033 |
| **real150** | 126 | 250 | 76 | 0.153±0.005 | **0.488±0.022** | 0.160±0.008 | 0.360±0.083 | 0.218±0.015 |
| **syn150** | 126 | 286 | 192 | 0.154±0.008 | 0.315±0.078 | 0.146±0.007 | 0.749±0.115 | 0.243±0.010 |
| **real200** | 167 | 332 | 99 | 0.162±0.015 | 0.435±0.128 | 0.150±0.013 | 0.395±0.279 | 0.202±0.025 |
| **syn200** | 167 | 377 | 232 | 0.172±0.012 | 0.267±0.149 | 0.150±0.010 | **0.824±0.188** | 0.252±0.006 |
| **real250** | 209 | 417 | 124 | 0.156±0.007 | 0.388±0.154 | 0.131±0.041 | 0.467±0.374 | 0.186±0.094 |
| **syn250** | 209 | 471 | 284 | 0.210±0.043 | 0.413±0.089 | 0.165±0.018 | 0.656±0.278 | 0.258±0.044 |
| **real300** | 250 | 499 | 146 | 0.158±0.012 | 0.335±0.141 | 0.145±0.017 | 0.621±0.350 | 0.218±0.042 |
| **syn300** | 250 | 568 | 308 | 0.207±0.025 | 0.425±0.083 | **0.179±0.019** | 0.739±0.079 | **0.287±0.024** |
| **real350** | 282 | 563 | 163 | 0.150±0.007 | 0.391±0.131 | 0.133±0.017 | 0.475±0.316 | 0.198±0.051 |
| **syn350** | 282 | 645 | 346 | 0.212±0.061 | 0.335±0.112 | 0.163±0.021 | 0.819±0.119 | 0.270±0.028 |
| **real400** | 312 | 624 | 187 | 0.160±0.018 | 0.363±0.138 | 0.147±0.012 | 0.616±0.235 | 0.233±0.021 |
| **syn400** | 312 | 720 | 374 | **0.213±0.043** | 0.392±0.097 | 0.174±0.021 | 0.787±0.093 | 0.284±0.027 |

**Synthetic minus real, per scale** (PR-AUC paired across the 5 shared seeds; %Δ = signed
`(syn - real) / real`):

| Scale | PR-AUC Δ | PR-AUC %Δ | macro-F1 Δ | macro-F1 %Δ | Precision Δ | Precision %Δ | Recall Δ | Recall %Δ | F1 Δ | F1 %Δ | PR-AUC paired p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 100 | -0.002 | -1.4% | +0.005 | +1.2% | +0.011 | +7.8% | +0.027 | +6.0% | +0.018 | +9.2% | 0.758 |
| 150 | +0.002 | +1.0% | -0.173 | -35.5% | -0.014 | -8.8% | +0.389 | +108.1% | +0.025 | +11.3% | 0.575 |
| 200 | +0.011 | +6.6% | -0.169 | -38.8% | +0.000 | +0.1% | +0.429 | +108.8% | +0.050 | +24.6% | 0.145 |
| 250 | +0.054 | +34.7% | +0.025 | +6.5% | +0.034 | +26.2% | +0.189 | +40.6% | +0.071 | +38.3% | 0.057 |
| 300 | +0.049 | +31.1% | +0.090 | +26.8% | +0.034 | +23.2% | +0.117 | +18.9% | +0.069 | +31.6% | 0.033 **✱** |
| 350 | +0.062 | +41.3% | -0.055 | -14.1% | +0.029 | +21.9% | +0.344 | +72.5% | +0.072 | +36.1% | 0.104 |
| 400 | +0.053 | +33.2% | +0.028 | +7.8% | +0.027 | +18.6% | +0.171 | +27.7% | +0.051 | +22.0% | 0.042 **✱** |
| **syn wins / 7** | **6** | – | **4** | – | **6** | – | **7** | – | **7** | – | |

<details><summary>Per-seed values (5 seeds × 14 configs, incl. tuned thresholds)</summary>

**Scale 100**
- `real100`: pr-auc [0.155, 0.1519, 0.1479, 0.1525, 0.1598], macro-f1 [0.4277, 0.3787, 0.4855, 0.2585, 0.4958], precision [0.1347, 0.1424, 0.1176, 0.1455, 0.1453], recall [0.44, 0.6133, 0.1067, 0.8533, 0.2267], f1 [0.2062, 0.2312, 0.1119, 0.2485, 0.1771]
- `syn100`: pr-auc [0.1389, 0.1372, 0.1643, 0.1609, 0.1553], macro-f1 [0.2356, 0.4816, 0.4637, 0.3727, 0.5179], precision [0.14, 0.129, 0.1545, 0.1424, 0.1731], recall [0.84, 0.2133, 0.4533, 0.6267, 0.24], f1 [0.24, 0.1608, 0.2305, 0.2321, 0.2011]
- thresholds — `real100` [0.144, 0.647, 0.412, 0.521, 0.621] · `syn100` [0.271, 0.658, 0.476, 0.222, 0.388]

**Scale 150**
- `real150`: pr-auc [0.1522, 0.1438, 0.1552, 0.1537, 0.1586], macro-f1 [0.5094, 0.468, 0.4837, 0.4675, 0.5121], precision [0.1622, 0.1512, 0.1556, 0.1567, 0.1727], recall [0.24, 0.4133, 0.3733, 0.4533, 0.32], f1 [0.1935, 0.2214, 0.2196, 0.2329, 0.2243]
- `syn150`: pr-auc [0.1515, 0.1437, 0.1644, 0.159, 0.1528], macro-f1 [0.1841, 0.322, 0.3367, 0.3377, 0.3935], precision [0.1449, 0.1364, 0.1485, 0.1436, 0.1543], recall [0.9467, 0.68, 0.7467, 0.7067, 0.6667], f1 [0.2513, 0.2272, 0.2478, 0.2387, 0.2506]
- thresholds — `real150` [0.151, 0.539, 0.597, 0.169, 0.687] · `syn150` [0.504, 0.837, 0.593, 0.565, 0.49]

**Scale 200**
- `real200`: pr-auc [0.1655, 0.1463, 0.1813, 0.1668, 0.1485], macro-f1 [0.2093, 0.4693, 0.5153, 0.4773, 0.5052], precision [0.1407, 0.1353, 0.1685, 0.1492, 0.156], recall [0.88, 0.3067, 0.2, 0.36, 0.2267], f1 [0.2426, 0.1878, 0.1829, 0.2109, 0.1848]
- `syn200`: pr-auc [0.1674, 0.1638, 0.1743, 0.1931, 0.1632], macro-f1 [0.1256, 0.2394, 0.3983, 0.4442, 0.1256], precision [0.1437, 0.1438, 0.1524, 0.1667, 0.1437], recall [1.0, 0.8667, 0.64, 0.6133, 1.0], f1 [0.2513, 0.2467, 0.2462, 0.2621, 0.2513]
- thresholds — `real200` [0.53, 0.168, 0.488, 0.657, 0.591] · `syn200` [0.424, 0.499, 0.664, 0.548, 0.4]

**Scale 250**
- `real250`: pr-auc [0.1546, 0.15, 0.1684, 0.1501, 0.1552], macro-f1 [0.3749, 0.4872, 0.4636, 0.4884, 0.1256], precision [0.1467, 0.1524, 0.0588, 0.1534, 0.1437], recall [0.6533, 0.3333, 0.0133, 0.3333, 1.0], f1 [0.2396, 0.2092, 0.0217, 0.2101, 0.2513]
- `syn250`: pr-auc [0.2841, 0.1787, 0.1815, 0.2104, 0.1931], macro-f1 [0.3637, 0.4974, 0.4741, 0.4478, 0.2827], precision [0.1702, 0.1589, 0.151, 0.195, 0.1515], recall [0.8667, 0.32, 0.3867, 0.84, 0.8667], f1 [0.2845, 0.2124, 0.2172, 0.3166, 0.2579]
- thresholds — `real250` [0.657, 0.279, 0.487, 0.456, 0.349] · `syn250` [0.271, 0.543, 0.64, 0.872, 0.405]

**Scale 300**
- `real300`: pr-auc [0.1486, 0.1443, 0.1649, 0.1604, 0.1726], macro-f1 [0.1619, 0.4377, 0.3023, 0.5143, 0.2605], precision [0.142, 0.1238, 0.1407, 0.169, 0.1521], recall [0.9467, 0.3467, 0.7467, 0.16, 0.9067], f1 [0.247, 0.1825, 0.2368, 0.1644, 0.2605]
- `syn300`: pr-auc [0.2175, 0.2223, 0.1914, 0.2332, 0.1726], macro-f1 [0.483, 0.4686, 0.4489, 0.4459, 0.2802], precision [0.189, 0.1938, 0.1771, 0.1899, 0.1462], recall [0.64, 0.7467, 0.68, 0.8, 0.8267], f1 [0.2918, 0.3077, 0.281, 0.3069, 0.2485]
- thresholds — `real300` [0.529, 0.414, 0.644, 0.446, 0.499] · `syn300` [0.856, 0.969, 0.749, 0.26, 0.421]

**Scale 350**
- `real350`: pr-auc [0.1578, 0.1521, 0.1495, 0.1506, 0.1384], macro-f1 [0.4, 0.4767, 0.1619, 0.4463, 0.4681], precision [0.1438, 0.1197, 0.142, 0.1494, 0.112], recall [0.5733, 0.1867, 0.9467, 0.48, 0.1867], f1 [0.2299, 0.1458, 0.247, 0.2278, 0.14]
- `syn350`: pr-auc [0.2105, 0.2013, 0.1577, 0.1748, 0.3136], macro-f1 [0.3084, 0.4541, 0.2878, 0.1863, 0.4403], precision [0.1599, 0.1745, 0.1411, 0.1452, 0.1921], recall [0.8933, 0.64, 0.7733, 0.9467, 0.84], f1 [0.2713, 0.2743, 0.2387, 0.2518, 0.3127]
- thresholds — `real350` [0.803, 0.487, 0.416, 0.707, 0.73] · `syn350` [0.683, 0.856, 0.455, 0.463, 0.695]

**Scale 400**
- `real400`: pr-auc [0.1911, 0.1466, 0.1511, 0.1591, 0.1526], macro-f1 [0.4632, 0.4697, 0.3251, 0.1386, 0.4203], precision [0.1653, 0.1421, 0.1335, 0.1437, 0.1495], recall [0.5333, 0.3467, 0.6533, 0.9867, 0.56], f1 [0.2524, 0.2016, 0.2217, 0.2508, 0.236]
- `syn400`: pr-auc [0.2566, 0.228, 0.2326, 0.1433, 0.2055], macro-f1 [0.4742, 0.4586, 0.4301, 0.2375, 0.3575], precision [0.192, 0.1799, 0.1912, 0.1419, 0.1654], recall [0.7067, 0.6667, 0.8667, 0.8533, 0.84], f1 [0.302, 0.2833, 0.3133, 0.2433, 0.2763]
- thresholds — `real400` [0.451, 0.744, 0.498, 0.454, 0.479] · `syn400` [0.808, 0.739, 0.762, 0.541, 0.457]
</details>

**Inference.**
- **The val fix worked on what it was meant to fix.** Exp 16's real400 recall was pinned at
  0.981 ± 0.015 with macro-F1 0.187; here real400 is 0.616 ± 0.235 with macro-F1 0.363. The
  indiscriminate firing is gone, and precision now exceeds the base rate for synthetic
  (0.163-0.179 vs a 0.144 floor) rather than sitting exactly on it in all 14 configs.
- **Synthetic separates cleanly from scale 250 onward — the strongest real-vs-synthetic signal in
  the ledger so far.** Synthetic PR-AUC jumps to 0.207-0.213 and holds, while real never leaves
  0.150-0.162 at any scale. Read against the floor: **synthetic 1.44-1.48×, real 1.04-1.13×**.
  Paired t-tests give p=0.033 (scale 300) and p=0.042 (scale 400); 250 and 350 point the same way at
  p=0.057 and p=0.104. Synthetic also wins recall and positive-F1 at **7/7** scales and precision at
  6/7.
- **But the separation comes from the TEST change, not the val change — and this needed the saved
  probabilities to establish.** Re-scoring Exp 17's per-example test probabilities on Exp 16's
  *identical* 356-example subset (history + target only; verified an exact subset — same keys, same
  labels) gives a mean PR-AUC delta of **-0.006** across all 14 configs, range -0.038 to +0.013. So on
  the old test definition the two experiments agree, and the val fix moved PR-AUC essentially not at
  all. That is expected in hindsight — PR-AUC is threshold-free, so val enters only through
  checkpoint selection. **The `clr_ans` rows are where synthetic and real actually differ.**
- **Still not a success story on the thresholded metrics.** Only **real150 (0.488)** clears the
  majority baseline's macro-F1 of 0.461; the other 13 configs remain below it. The val fix narrowed
  the gap without closing it — at 165-720 training rows these models are genuinely weak.
- **Real's failure mode changed from bias to instability.** Exp 16's real over-fired consistently.
  Here it thrashes: real250 recall 0.467 ± **0.374**, real300 0.621 ± 0.350, real350 0.475 ± 0.316 —
  individual seeds range from 0.11 to 0.99. Synthetic's stds are a third of that at scale ≥300
  (syn300 0.739 ± 0.079). Real training data does not determine a stable operating point at this
  volume; synthetic does. This is a *different* claim from the Exp 11-16 over-firing finding and
  should not be merged with it.
- **No scaling trend for real; a step change for synthetic.** Real is flat 0.153 → 0.160 across a
  3.8× data increase. Synthetic is flat 0.151 → 0.172 through scale 200, then steps to ~0.21 and
  stays. Whether that step is real or a 5-seed artefact is unresolved — it is a single discontinuity,
  and Exp 12's "3 checkpoints straight" trend looked equally convincing before Exp 14 destroyed it.

**What more.** `result_exp_17_probs.json` now holds per-example test probabilities for all 70 runs
(522 examples each), which unblocks two parked threads at zero compute: bootstrap CIs on the test
set, and example-level **paired** significance testing between sources (far more power at n=5 than
tests on seed means). Both should run before the scale-250 step change is either believed or
dismissed. The `clr_ans`-driven separation also deserves a direct look — which of the 166 added rows
the two sources disagree on is answerable straight from the saved probabilities.

**Known label noise (documented, not filtered).** A hand read of the 60 distinct question-shaped
`clr_ans` found ~7 that are genuinely underspecified standalone and so arguably mislabelled 0
(`"Yes, where?"`, `"Yes, does he?"`, `"Which insect?"`, …); 5 survive into the test set, **1.0%**.
The bias is one-directional — it penalises a model that correctly flags them. They were **not**
dropped: identifying them requires exactly the ambiguity judgement the classifier is under test for,
and building that judgement into the ground truth would make the experiment partly a measure of
agreement with the annotator-of-convenience. Expected PR-AUC cost at this rate is -0.016 to -0.030.

---

## Experiment 18 — FULL CONTEXT (kernel `fullctx-matched` v1)
*(New builders `build_fullctx_test.py` / `build_fullctx_pools.py`, new notebook
`notebooks/fullctx/`. 14 configs × 5 seeds = 70 trainings, 2.66h, zero errors, every
invariant assert passed. Spec: `matched_setup.md` + `fullctx_challenges.md`.)*

**Goal.** Exp 17 with full context instead of question-only. Each example now carries the turns
preceding the one being judged:
`[CTX] story / [USR] q1 / [ASST] a1 / ... / [USR] q_k` with the judged turn always last.
**Training rows are the same occurrences and the same counts as Exp 17** (pools 820 / 2,197,
one-positive-per-dialogue asserted) — only the serialization differs, so any change is attributable
to the input representation.

**Setup.** Test 645 examples / 78 positive / **12.1%** / 78 stories, from the same 658 raw rows as
Exp 17. No Max: full context keeps the history in the string, so only 13 rows collide (vs 136 under
question-only) and both annotations of a context-dependent turn survive — positives go 75 → **78**.
Where rows do collide the rule is **annotation wins**, not max. Val from per-source pools built with
the test recipe (real 2,470 rows / 11.3% pos; syn 4,212 / 20.1%). `MAX_LENGTH` auto-selected 1024,
0% truncated. Branch turns are val/test only; sibling replies share one prefix and never chain.

**The position-only probe is reinstated** — logistic regression on nothing but `[USR]`/`[ASST]`
counts. It was degenerate under question-only (every row had one `[USR]`, zero `[ASST]`) and is
measurable here. Fitted **per run** on that run's own training rows, threshold tuned on that run's
val, then frozen — the same treatment the model gets.

Both probes are fixed values (see footnote below for why) — one fitted on real turn-counts, one on
synthetic — so each is listed once rather than repeated per scale.

| Row | stories | n_train | PR-AUC | macro-F1 | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| **majority (0)** | – | – | 0.121 | **0.468** | 0.000 | 0.000 | 0.000 |
| **real position probe** | – | – | *0.150* | *0.405* | *0.174* | *1.000* | *0.296* |
| **syn position probe** | – | – | *0.150* | *0.401* | *0.071* | *0.231* | *0.109* |
| **real100** | 82 | 165 | 0.124±0.007 | 0.385±0.123 | 0.082±0.059 | 0.395±0.495 | 0.117±0.110 |
| **syn100** | 82 | 189 | 0.133±0.011 | 0.304±0.160 | 0.119±0.018 | 0.682±0.319 | 0.200±0.038 |
| **real150** | 126 | 250 | 0.123±0.009 | 0.398±0.051 | 0.143±0.031 | 0.741±0.339 | 0.235±0.069 |
| **syn150** | 126 | 286 | 0.125±0.005 | 0.367±0.101 | 0.118±0.018 | 0.582±0.271 | 0.194±0.037 |
| **real200** | 167 | 332 | 0.123±0.012 | 0.363±0.085 | 0.151±0.021 | 0.872±0.156 | 0.257±0.035 |
| **syn200** | 167 | 377 | 0.108±0.019 | 0.271±0.095 | 0.104±0.035 | 0.667±0.342 | 0.179±0.065 |
| **real250** | 209 | 417 | 0.120±0.003 | 0.396±0.020 | 0.168±0.005 | **0.964±0.032** | 0.286±0.007 |
| **syn250** | 209 | 471 | 0.117±0.008 | 0.328±0.098 | 0.123±0.009 | 0.695±0.210 | 0.207±0.020 |
| **real300** | 250 | 499 | **0.143±0.021** | **0.429±0.034** | **0.175±0.008** | 0.920±0.081 | **0.293±0.010** |
| **syn300** | 250 | 568 | 0.101±0.016 | 0.338±0.086 | 0.087±0.033 | 0.410±0.250 | 0.140±0.058 |
| **real350** | 282 | 563 | 0.132±0.008 | 0.413±0.015 | 0.170±0.007 | 0.933±0.115 | 0.287±0.016 |
| **syn350** | 282 | 645 | 0.108±0.020 | 0.324±0.082 | 0.086±0.049 | 0.503±0.386 | 0.142±0.095 |
| **real400** | 312 | 624 | 0.121±0.004 | 0.405±0.007 | 0.169±0.004 | 0.946±0.017 | 0.286±0.006 |
| **syn400** | 312 | 720 | 0.100±0.021 | 0.368±0.049 | 0.087±0.035 | 0.405±0.292 | 0.141±0.066 |

**Synthetic minus real, per scale** (PR-AUC paired across the 5 shared seeds; %Δ = signed
`(syn - real) / real`):

| Scale | PR-AUC Δ | PR-AUC %Δ | macro-F1 Δ | macro-F1 %Δ | Precision Δ | Precision %Δ | Recall Δ | Recall %Δ | F1 Δ | F1 %Δ | PR-AUC paired p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 100 | +0.008 | +6.8% | -0.080 | -20.9% | +0.037 | +45.1% | +0.287 | +72.7% | +0.083 | +70.5% | 0.309 |
| 150 | +0.002 | +1.5% | -0.031 | -7.8% | -0.024 | -17.0% | -0.159 | -21.4% | -0.041 | -17.3% | 0.743 |
| 200 | -0.014 | -11.8% | -0.093 | -25.5% | -0.047 | -31.3% | -0.205 | -23.5% | -0.078 | -30.5% | 0.189 |
| 250 | -0.003 | -2.3% | -0.068 | -17.1% | -0.045 | -26.7% | -0.269 | -27.9% | -0.078 | -27.4% | 0.526 |
| 300 | -0.042 | -29.6% | -0.091 | -21.1% | -0.088 | -50.3% | -0.510 | -55.4% | -0.153 | -52.2% | 0.012 **✱** |
| 350 | -0.023 | -17.7% | -0.089 | -21.5% | -0.084 | -49.3% | -0.431 | -46.1% | -0.145 | -50.5% | 0.083 |
| 400 | -0.021 | -17.7% | -0.037 | -9.2% | -0.081 | -48.2% | -0.541 | -57.2% | -0.145 | -50.6% | 0.108 |
| **syn wins / 7** | **2** | – | **0** | – | **1** | – | **1** | – | **1** | – | |

<details><summary>Per-seed values (5 seeds × 14 configs, incl. tuned thresholds)</summary>

**Scale 100**
- `real100`: pr-auc [0.1236, 0.1298, 0.1333, 0.1153, 0.1202], macro-f1 [0.2294, 0.2746, 0.4652, 0.4641, 0.4904], precision [0.1266, 0.1391, 0.0, 0.0426, 0.1034], recall [0.9103, 0.9615, 0.0, 0.0256, 0.0769], f1 [0.2222, 0.2431, 0.0, 0.032, 0.0882]
- `syn100`: pr-auc [0.1318, 0.1214, 0.1348, 0.1501, 0.126], macro-f1 [0.1079, 0.4173, 0.4163, 0.1522, 0.4278], precision [0.1209, 0.094, 0.1436, 0.1256, 0.1127], recall [1.0, 0.3205, 0.6795, 1.0, 0.4103], f1 [0.2158, 0.1453, 0.2371, 0.2232, 0.1768]
- thresholds — `real100` [0.319, 0.609, 0.652, 0.995, 0.6] · `syn100` [0.243, 0.568, 0.597, 0.555, 0.422]

**Scale 150**
- `real150`: pr-auc [0.1137, 0.1179, 0.1368, 0.1266, 0.1222], macro-f1 [0.3941, 0.4042, 0.3255, 0.4701, 0.3983], precision [0.1392, 0.1723, 0.1426, 0.0929, 0.1667], recall [0.7051, 0.9872, 0.8974, 0.1667, 0.9487], f1 [0.2326, 0.2933, 0.246, 0.1193, 0.2835]
- `syn150`: pr-auc [0.1266, 0.1237, 0.1217, 0.1216, 0.1328], macro-f1 [0.377, 0.407, 0.4506, 0.4088, 0.1938], precision [0.1341, 0.1194, 0.1211, 0.0886, 0.1294], recall [0.7051, 0.5128, 0.3974, 0.3077, 0.9872], f1 [0.2254, 0.1937, 0.1856, 0.1375, 0.2288]
- thresholds — `real150` [0.646, 0.494, 0.601, 0.994, 0.266] · `syn150` [0.226, 0.722, 0.544, 0.682, 0.035]

**Scale 200**
- `real200`: pr-auc [0.1124, 0.1427, 0.1183, 0.1186, 0.1212], macro-f1 [0.4086, 0.4092, 0.3841, 0.4025, 0.2119], precision [0.1749, 0.1556, 0.1269, 0.1667, 0.1318], recall [1.0, 0.8077, 0.6282, 0.9359, 0.9872], f1 [0.2977, 0.2609, 0.2112, 0.2829, 0.2326]
- `syn200`: pr-auc [0.122, 0.1212, 0.0918, 0.1227, 0.0828], macro-f1 [0.2629, 0.3285, 0.3276, 0.1079, 0.3268], precision [0.1371, 0.1264, 0.0812, 0.1209, 0.0534], recall [0.9615, 0.7436, 0.3974, 1.0, 0.2308], f1 [0.24, 0.216, 0.1348, 0.2158, 0.0867]
- thresholds — `real200` [0.737, 0.768, 0.879, 0.515, 0.134] · `syn200` [0.278, 0.531, 0.08, 0.135, 0.234]

**Scale 250**
- `real250`: pr-auc [0.1158, 0.1214, 0.124, 0.12, 0.1186], macro-f1 [0.4035, 0.4082, 0.3607, 0.4064, 0.4029], precision [0.1708, 0.1659, 0.1601, 0.1705, 0.1719], recall [0.9744, 0.9103, 0.9872, 0.9615, 0.9872], f1 [0.2906, 0.2806, 0.2755, 0.2896, 0.2928]
- `syn250`: pr-auc [0.1127, 0.112, 0.1185, 0.1113, 0.1313], macro-f1 [0.4172, 0.3334, 0.3994, 0.3242, 0.168], precision [0.1104, 0.1185, 0.1317, 0.1269, 0.1275], recall [0.4231, 0.6667, 0.6282, 0.7564, 1.0], f1 [0.1751, 0.2012, 0.2178, 0.2173, 0.2261]
- thresholds — `real250` [0.901, 0.75, 0.916, 0.584, 0.649] · `syn250` [0.999, 0.077, 0.893, 0.963, 0.739]

**Scale 300**
- `real300`: pr-auc [0.1236, 0.1496, 0.1237, 0.1746, 0.1461], macro-f1 [0.4047, 0.4356, 0.4138, 0.4858, 0.4049], precision [0.1712, 0.1675, 0.1728, 0.189, 0.1737], recall [0.9744, 0.8333, 0.9615, 0.8333, 1.0], f1 [0.2912, 0.279, 0.293, 0.3081, 0.296]
- `syn300`: pr-auc [0.0946, 0.0928, 0.1123, 0.1225, 0.0828], macro-f1 [0.4563, 0.2445, 0.3934, 0.28, 0.3175], precision [0.0828, 0.0449, 0.1183, 0.121, 0.0672], recall [0.1667, 0.2436, 0.5385, 0.7821, 0.3205], f1 [0.1106, 0.0758, 0.194, 0.2096, 0.1111]
- thresholds — `real300` [0.697, 0.79, 0.746, 0.985, 0.756] · `syn300` [0.804, 0.038, 0.055, 0.013, 0.293]

**Scale 350**
- `real350`: pr-auc [0.129, 0.1327, 0.1267, 0.1247, 0.1445], macro-f1 [0.4064, 0.4061, 0.4389, 0.4097, 0.4049], precision [0.1705, 0.1741, 0.1579, 0.1727, 0.1737], recall [0.9615, 1.0, 0.7308, 0.9744, 1.0], f1 [0.2896, 0.2966, 0.2597, 0.2934, 0.296]
- `syn350`: pr-auc [0.0781, 0.13, 0.1133, 0.1194, 0.1004], macro-f1 [0.3027, 0.2806, 0.2488, 0.3295, 0.4606], precision [0.0378, 0.1282, 0.1186, 0.1191, 0.027], recall [0.1667, 0.8462, 0.8077, 0.6795, 0.0128], f1 [0.0616, 0.2226, 0.2069, 0.2027, 0.0174]
- thresholds — `real350` [0.897, 0.869, 0.876, 0.248, 0.711] · `syn350` [0.445, 0.003, 0.045, 0.011, 0.432]

**Scale 400**
- `real400`: pr-auc [0.1264, 0.1186, 0.1241, 0.1198, 0.1171], macro-f1 [0.4175, 0.3992, 0.4037, 0.4015, 0.4045], precision [0.174, 0.1644, 0.167, 0.1689, 0.1686], recall [0.9615, 0.9231, 0.9359, 0.9615, 0.9487], f1 [0.2947, 0.2791, 0.2835, 0.2874, 0.2863]
- `syn400`: pr-auc [0.0836, 0.1236, 0.0842, 0.1218, 0.0859], macro-f1 [0.4254, 0.3662, 0.3294, 0.3108, 0.4085], precision [0.0663, 0.1235, 0.0562, 0.1284, 0.0628], recall [0.1667, 0.641, 0.2436, 0.7949, 0.1795], f1 [0.0949, 0.207, 0.0913, 0.221, 0.093]
- thresholds — `real400` [0.719, 0.904, 0.847, 0.239, 0.962] · `syn400` [0.452, 0.541, 0.113, 0.029, 0.993]
</details>

**Inference.**
- **Nothing beats turn-counting. 0 of 14 configs clear the position probe**, and 0 of 14 clear the
  majority baseline's macro-F1 (0.468). The best config, `real300` at PR-AUC 0.143, is still 0.007
  *below* the probe; six configs sit below the 0.121 no-skill floor outright (`syn400` 0.100,
  `syn300` 0.101). Without the probe, `real300` at 0.143 against a 0.121 floor would have read as a
  modest positive — it is not.
- **This is Exp 6's V2 finding, reproduced at scale under a matched design.** Exp 6 measured naive
  full context at 0.309 against a 0.338 probe and concluded "keeping full context hurts; keep V1
  (jitter)". Exp 18 gets the same verdict on seven scales, five seeds, a leakage-free test and
  proper real-vs-synthetic matching. Full context **without positional de-confounding learns less
  than counting turns** — and `convert_data.py`'s jitter, the only mechanism the project ever had
  for breaking that confound, is banned from this line of work.
- **0.150 is a conservative ceiling; the real turn-counting ceiling is much higher.** The test's
  positive rate by depth is non-monotone — 1 turn 0%, **2 turns 30%**, 3 turns 9%, 4 turns 0% — so a
  *linear* probe cannot exploit it. Fitting one-hot depth instead gives 0.167, and an oracle that
  ranks by each tier's own test positive rate reaches **0.278**. So a classifier knowing *only* the
  turn count, and nothing about language, beats every ModernBERT here by a wide margin.
- **Synthetic's Exp 17 advantage reverses.** Synthetic won PR-AUC 6/7 in Exp 17; here it wins
  **2/7**, and real wins scale 300 significantly (p=0.012). Exp 17's scale-250 step change (synthetic
  jumping to ~0.21 and holding) does **not** reappear — synthetic instead *declines* with scale,
  0.133 → 0.100. Since the training rows are identical to Exp 17, the reversal is caused by the
  serialization. The likely mechanism is the parked depth confound: synthetic's turn 3 is
  **678/678 positive** while real's deeper turns are *less* ambiguous (1 prior turn 49% vs 2 prior
  turns 28%), so once the model can see depth, synthetic's training signal points the wrong way for
  this test.
- **Real "wins" by over-firing, again.** `real250`-`real400` reach recall 0.92-0.96 with precision
  stuck at ~0.17 against a 0.121 base rate. The same balance pathology as every earlier experiment;
  it is not evidence that real content is better.

**On the probe's identical value — verified, not a bug.** Each source's probe reads the same value
(4-6 decimal places) at all 7 scales and all 5 seeds, despite being fitted on genuinely different
training data every time. Checked directly against the data files, offline, seed by seed at scale
400: `n_train` for real ranges 622-629 across the 5 seeds and the 5 resulting training sets have 5
distinct fingerprints (no two seeds sample the same dialogues); the fitted coefficients differ
correspondingly (real `[USR]` coefficient 2.90-2.96 across seeds; syn 0.83-0.95); and the per-tier
predicted probabilities are not bit-identical either (real's 2-prior-turn tier ranges 0.789-0.808
across seeds). Fitting is genuinely re-run every time, on genuinely different data.

What *is* invariant: the test set has only **4 distinct feature vectors** (`[#ASST, #USR]` only
takes the 4 values that occur in the data), and for every seed and scale the fitted model ranks
those 4 tiers in the **same monotone order** — real's order never flips, syn's never flips. PR-AUC
depends only on rank order (with ties resolved by group), so once the ordering is fixed the value is
a function of the test labels alone, not of the exact fit — hence identical PR-AUC despite different
coefficients. Precision/recall/F1 collapse the same way: the tuned threshold moves seed to seed
(real: 0.789-0.808) but always lands in the same gap between two tiers' probabilities (~0.80 vs
~0.999 for real), so every seed produces the identical binary prediction on all 645 test rows. Real's
coefficients run ~3x synthetic's, and probe precision/recall are 0.174/1.000 for real vs 0.071/0.231
for syn — two genuinely different fitted models that happen to agree on ranking. Treat each source's
probe as one fixed ceiling per source, not a per-scale measurement — but not because it was only
fitted once.

**What more.** Full context is not viable on this data without addressing the depth confound, which
is the one thing `fullctx_challenges.md` parked by decision. Three options, none free: reinstate a
jitter-equivalent (built fresh, since `convert_data.py` is banned); rebalance depth by construction
so turn count carries no signal; or accept question-only as the working input mode and record
full context as a closed negative. Given Exp 6, Exp 7 and now Exp 18 all reach the same verdict by
different routes, the third is the honest default. `result_exp_18_probs.json` holds per-example test
probabilities for all 70 runs if anyone wants to interrogate this further without retraining.

---

## Experiment 19 — Question-only, ALL-STORIES test (kernel `qonly-matched` v3)
*(Same spec as Exp 17. New builder `build_qonly_test_all.py` (Exp 17's `build_qonly_test.py` left
untouched). 14 configs × 5 seeds = 70 trainings, 3.10h, zero errors, every invariant assert
passed.)*

**Goal.** Exp 17 restricted the test to pool A (the 82 non-temporal ambiguity-marked stories). This
repeats Exp 17's exact recipe over the **entirety of `coqa_abg_test.json`** — all 500 stories,
temporal-marked and never-ambiguous ones included — to see whether the Exp 17 finding holds once
the test is not curated down to a story subset. **Training, val and all matched-sampling machinery
are byte-identical to Exp 17** — only the test file changes.

**Setup.** Test built from all 500 stories: 1,055 entries → quality filter (10 `unknown_answer`,
8 `single_branch`) → 1,037 kept → 2,726 raw rows (1,457 history + 1,037 target + 232 `clr_ans`)
→ Max-collapsed on `(story_id, question_text)`, 631 rows collapsed, 42 conflicts resolved →
**2,095 examples, 100 positive, 4.77%, 495 stories**. Compare Exp 17's 522/75/14.4%/78 — roughly
4× the examples, similar positive count, spread over a much larger negative pool.

| Row | stories | n_train | n_val | PR-AUC | macro-F1 | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|---|
| **majority (0)** | – | – | – | 0.048 | **0.488** | 0.000 | 0.000 | 0.000 |
| **real100** | 82 | 165 | 42 | 0.046±0.006 | 0.351±0.158 | 0.038±0.022 | 0.442±0.370 | 0.068±0.039 |
| **syn100** | 82 | 189 | 156 | 0.054±0.004 | 0.219±0.149 | 0.050±0.005 | 0.762±0.257 | 0.092±0.006 |
| **real150** | 126 | 250 | 76 | 0.047±0.007 | **0.400±0.077** | 0.049±0.009 | 0.418±0.179 | 0.087±0.015 |
| **syn150** | 126 | 286 | 192 | 0.054±0.009 | 0.150±0.065 | 0.047±0.003 | **0.868±0.125** | 0.089±0.006 |
| **real200** | 167 | 332 | 99 | 0.055±0.007 | 0.399±0.173 | 0.046±0.009 | 0.320±0.368 | 0.073±0.016 |
| **syn200** | 167 | 377 | 232 | 0.059±0.008 | 0.194±0.177 | 0.051±0.005 | 0.818±0.242 | 0.096±0.006 |
| **real250** | 209 | 417 | 124 | 0.047±0.010 | 0.267±0.133 | 0.051±0.013 | 0.688±0.192 | 0.094±0.018 |
| **syn250** | 209 | 471 | 284 | 0.069±0.019 | 0.290±0.149 | 0.058±0.009 | 0.772±0.198 | 0.107±0.014 |
| **real300** | 250 | 499 | 146 | 0.047±0.003 | 0.321±0.171 | 0.049±0.005 | 0.522±0.354 | 0.084±0.006 |
| **syn300** | 250 | 568 | 308 | 0.063±0.012 | 0.289±0.112 | 0.057±0.006 | 0.786±0.095 | 0.106±0.010 |
| **real350** | 282 | 563 | 163 | 0.056±0.011 | 0.294±0.163 | 0.049±0.009 | 0.624±0.251 | 0.091±0.015 |
| **syn350** | 282 | 645 | 346 | 0.063±0.018 | 0.355±0.052 | 0.058±0.006 | 0.678±0.060 | 0.107±0.010 |
| **real400** | 312 | 624 | 187 | 0.056±0.008 | 0.266±0.158 | 0.046±0.007 | 0.654±0.391 | 0.080±0.028 |
| **syn400** | 312 | 720 | 374 | **0.082±0.005** | 0.353±0.071 | **0.059±0.004** | 0.694±0.127 | **0.109±0.006** |

**Synthetic minus real, per scale** (PR-AUC paired across the 5 shared seeds; %Δ = signed `(syn - real) / real`):

| Scale | PR-AUC Δ | PR-AUC %Δ | macro-F1 Δ | macro-F1 %Δ | Precision Δ | Precision %Δ | Recall Δ | Recall %Δ | F1 Δ | F1 %Δ | PR-AUC paired p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 100 | +0.009 | +19.5% | -0.133 | -37.8% | +0.012 | +30.6% | +0.320 | +72.4% | +0.024 | +34.9% | 0.122 |
| 150 | +0.007 | +14.1% | -0.249 | -62.4% | -0.002 | -4.1% | +0.450 | +107.7% | +0.003 | +3.2% | 0.239 |
| 200 | +0.005 | +8.4% | -0.206 | -51.5% | +0.005 | +11.3% | +0.498 | +155.6% | +0.023 | +31.0% | 0.415 |
| 250 | +0.022 | +46.7% | +0.024 | +8.9% | +0.007 | +13.0% | +0.084 | +12.2% | +0.013 | +13.9% | 0.098 |
| 300 | +0.016 | +33.8% | -0.032 | -9.9% | +0.008 | +15.7% | +0.264 | +50.6% | +0.022 | +26.3% | 0.067 |
| 350 | +0.007 | +12.1% | +0.061 | +20.7% | +0.009 | +17.8% | +0.054 | +8.7% | +0.016 | +18.1% | 0.545 |
| 400 | +0.025 | +45.3% | +0.086 | +32.4% | +0.013 | +29.4% | +0.040 | +6.1% | +0.029 | +36.5% | 0.000 **✱** |
| **syn wins / 7** | **7** | – | **3** | – | **6** | – | **7** | – | **7** | – | |

<details><summary>Per-seed values (5 seeds x 14 configs, incl. tuned thresholds)</summary>

**Scale 100**
- `real100`: pr-auc [0.0503, 0.054, 0.0406, 0.041, 0.0424], macro-f1 [0.4816, 0.314, 0.3721, 0.1011, 0.4878], precision [0.0534, 0.0512, 0.0393, 0.0472, 0.0], recall [0.21, 0.68, 0.39, 0.93, 0.0], f1 [0.0852, 0.0953, 0.0714, 0.0899, 0.0]
- `syn100`: pr-auc [0.0554, 0.0469, 0.0561, 0.0585, 0.0555], macro-f1 [0.1301, 0.2543, 0.4617, 0.0868, 0.1603], precision [0.0488, 0.0448, 0.0591, 0.0488, 0.0478], recall [0.93, 0.68, 0.35, 0.98, 0.87], f1 [0.0928, 0.0841, 0.1012, 0.0929, 0.0906]
- thresholds — `real100` [0.461, 0.773, 0.325, 0.224, 0.851] · `syn100` [0.327, 0.515, 0.693, 0.522, 0.278]

**Scale 150**
- `real150`: pr-auc [0.0482, 0.0471, 0.058, 0.0409, 0.0427], macro-f1 [0.3062, 0.4685, 0.4434, 0.3256, 0.4539], precision [0.0478, 0.0515, 0.0631, 0.0417, 0.042], recall [0.64, 0.25, 0.47, 0.51, 0.22], f1 [0.089, 0.0855, 0.1112, 0.0771, 0.0705]
- `syn150`: pr-auc [0.0489, 0.0514, 0.0574, 0.0443, 0.0686], macro-f1 [0.1226, 0.2422, 0.1918, 0.1129, 0.0825], precision [0.0489, 0.0427, 0.0494, 0.0465, 0.0486], recall [0.94, 0.66, 0.86, 0.9, 0.98], f1 [0.0929, 0.0801, 0.0935, 0.0884, 0.0925]
- thresholds — `real150` [0.475, 0.677, 0.429, 0.321, 0.622] · `syn150` [0.464, 0.484, 0.5, 0.447, 0.605]

**Scale 200**
- `real200`: pr-auc [0.0569, 0.05, 0.0531, 0.0651, 0.0478], macro-f1 [0.4525, 0.5017, 0.485, 0.0921, 0.4637], precision [0.0427, 0.0536, 0.0529, 0.0486, 0.0317], recall [0.23, 0.09, 0.19, 0.97, 0.12], f1 [0.072, 0.0672, 0.0828, 0.0926, 0.0501]
- `syn200`: pr-auc [0.0682, 0.0547, 0.0495, 0.0563, 0.067], macro-f1 [0.4211, 0.0508, 0.3489, 0.0656, 0.081], precision [0.0595, 0.048, 0.0511, 0.0482, 0.0489], recall [0.51, 1.0, 0.6, 0.99, 0.99], f1 [0.1066, 0.0915, 0.0941, 0.0919, 0.0933]
- thresholds — `real200` [0.684, 0.411, 0.76, 0.313, 0.532] · `syn200` [0.382, 0.371, 0.63, 0.383, 0.461]

**Scale 250**
- `real250`: pr-auc [0.0519, 0.0461, 0.0382, 0.0388, 0.0614], macro-f1 [0.2072, 0.3001, 0.1379, 0.2077, 0.4805], precision [0.0516, 0.0433, 0.044, 0.0449, 0.0733], recall [0.88, 0.58, 0.82, 0.75, 0.41], f1 [0.0975, 0.0807, 0.0835, 0.0847, 0.1244]
- `syn250`: pr-auc [0.0896, 0.0467, 0.0646, 0.0881, 0.0579], macro-f1 [0.2934, 0.057, 0.4121, 0.4257, 0.2642], precision [0.0575, 0.0478, 0.0556, 0.0721, 0.0574], recall [0.83, 0.99, 0.49, 0.66, 0.89], f1 [0.1075, 0.0912, 0.0998, 0.1299, 0.1079]
- thresholds — `real250` [0.404, 0.477, 0.475, 0.37, 0.551] · `syn250` [0.776, 0.282, 0.933, 0.924, 0.855]

**Scale 300**
- `real300`: pr-auc [0.045, 0.0447, 0.0505, 0.0502, 0.0449], macro-f1 [0.2519, 0.5021, 0.4786, 0.2805, 0.0907], precision [0.044, 0.0586, 0.0479, 0.0474, 0.0476], recall [0.67, 0.13, 0.18, 0.68, 0.95], f1 [0.0827, 0.0807, 0.0756, 0.0885, 0.0907]
- `syn300`: pr-auc [0.076, 0.0539, 0.0602, 0.0493, 0.0755], macro-f1 [0.3141, 0.0968, 0.3134, 0.3338, 0.387], precision [0.0579, 0.047, 0.059, 0.0559, 0.0642], recall [0.79, 0.93, 0.81, 0.71, 0.69], f1 [0.1078, 0.0895, 0.1099, 0.1036, 0.1175]
- thresholds — `real300` [0.463, 0.376, 0.563, 0.488, 0.493] · `syn300` [0.707, 0.445, 0.848, 0.656, 0.981]

**Scale 350**
- `real350`: pr-auc [0.0496, 0.0615, 0.0649, 0.0408, 0.0653], macro-f1 [0.2048, 0.4091, 0.4205, 0.387, 0.0482], precision [0.0442, 0.0548, 0.0609, 0.0393, 0.0478], recall [0.74, 0.49, 0.53, 0.36, 1.0], f1 [0.0834, 0.0986, 0.1093, 0.0709, 0.0913]
- `syn350`: pr-auc [0.0937, 0.0583, 0.0492, 0.0514, 0.0633], macro-f1 [0.3972, 0.339, 0.28, 0.347, 0.4096], precision [0.0659, 0.0567, 0.0514, 0.0547, 0.0626], recall [0.68, 0.71, 0.75, 0.66, 0.59], f1 [0.1201, 0.105, 0.0962, 0.1011, 0.1131]
- thresholds — `real350` [0.542, 0.469, 0.361, 0.427, 0.463] · `syn350` [0.687, 0.824, 0.527, 0.789, 0.897]

**Scale 400**
- `real400`: pr-auc [0.0518, 0.0479, 0.0597, 0.0682, 0.0541], macro-f1 [0.3275, 0.4932, 0.2569, 0.1808, 0.0736], precision [0.044, 0.0341, 0.0501, 0.0521, 0.049], recall [0.54, 0.03, 0.77, 0.93, 1.0], f1 [0.0813, 0.0319, 0.0941, 0.0987, 0.0935]
- `syn400`: pr-auc [0.0795, 0.0765, 0.0884, 0.0854, 0.079], macro-f1 [0.4233, 0.3591, 0.399, 0.2376, 0.3447], precision [0.0648, 0.0613, 0.0585, 0.0537, 0.0588], recall [0.57, 0.73, 0.57, 0.87, 0.73], f1 [0.1163, 0.1131, 0.1061, 0.1012, 0.1089]
- thresholds — `real400` [0.447, 0.62, 0.484, 0.329, 0.657] · `syn400` [0.965, 0.966, 0.907, 0.526, 0.973]

</details>

**Inference.**
- **Synthetic wins clearly and consistently: PR-AUC 7/7, recall 7/7, F1 7/7, precision 6/7.** Real
  only wins macro-F1, and even there just 4/7. `syn400` is the standout config — best PR-AUC
  (0.082, **1.72× the 0.048 floor**), best precision, best F1.
- **Real repeatedly fails to clear its own test's floor.** `real100` (0.046), `real150` (0.047),
  `real250` (0.047) and `real300` (0.047) all sit **at or below** the 0.048 majority-PR-AUC floor —
  a model trained on real data at those scales ranks ambiguous turns no better than a constant
  predictor. Every synthetic config clears the floor at every scale.
- **The majority-class macro-F1 baseline is unusually strong here (0.488), and it is the imbalance
  itself that makes it strong.** At 4.8% positive, always predicting 0 already scores near-perfect
  on the dominant class, and macro-F1 averages that with the (zero) positive-class score. **0 of 14
  trained configs clear it** — worse than Exp 17's 13/14 miss, against a *higher* bar. This is a
  property of the metric under extreme imbalance, not evidence the models regressed.
- **No scale-250 step change.** Exp 17's synthetic PR-AUC jumped to ~0.21 at scale 250 and held.
  Here synthetic climbs steadily — 0.054, 0.054, 0.059, 0.069, 0.063, 0.063, 0.082 — peaking at
  the last scale rather than stepping early. Different test, different curve shape; the step was
  not a general property of synthetic training.
- **Absolute PR-AUC is not comparable to Exp 17.** The floor moved from 0.144 to 0.048, so 0.082
  here and 0.213 there are not on the same scale — only the within-test comparisons (syn vs real,
  vs that test's own floor) carry over.

**What more.** As with Exp 17, `result_exp_19_probs.json` holds per-example test probabilities for
all 70 runs, enabling paired significance tests and bootstrap CIs without retraining.

---

## Experiment 20 — FULL CONTEXT, ALL-STORIES test (kernel `fullctx-matched` v2)
*(Same spec as Exp 18. New builder `build_fullctx_test_all.py` (Exp 18's `build_fullctx_test.py`
left untouched). 14 configs × 5 seeds = 70 trainings, 3.40h, zero errors, every invariant assert
passed.)*

**Goal.** The full-context counterpart to Exp 19 — same all-500-stories test universe, full-context
serialization instead of question-only. Checks whether Exp 18's "full context loses to
turn-counting" verdict, and the syn-vs-real reversal relative to question-only, replicate on a test
set built independently of pool A. **Training, val and matched sampling are byte-identical to
Exp 18.**

**Setup.** Same 1,037 kept entries as Exp 19, same 2,726 raw rows, full-context serialization (no
Max; dedup on `(story_id, input_text)` with annotation-wins). Only 52 of the 2,726 rows collide
(vs Exp 19's 631 under question-only), 3 resolved by annotation → **2,674 examples, 105 positive,
3.93%, 495 stories** (1,037 annotated, 1,637 assumed by origin). Compare Exp 18's 645/78/12.1%.
`MAX_LENGTH` stayed 1024. Position probe reinstated, same per-run fit-and-freeze treatment as
Exp 18. Test depth x label: 1 turn 0%, 2 turns 8%, 3 turns 5%, 4 turns 0%.

Both probes are fixed values (see footnote below for why) -- one fitted on real turn-counts, one on synthetic -- so each is listed once rather than repeated per scale.

| Row | stories | n_train | PR-AUC | macro-F1 | Precision | Recall | F1 |
|---|---|---|---|---|---|---|---|
| **majority (0)** | – | – | 0.039 | **0.490** | 0.000 | 0.000 | 0.000 |
| **real position probe** | – | – | *0.058* | *0.342* | *0.063* | *1.000* | *0.119* |
| **syn position probe** | – | – | *0.058* | *0.461* | *0.043* | *0.267* | *0.074* |
| **real100** | 82 | 165 | 0.056±0.007 | **0.421±0.086** | 0.054±0.006 | 0.501±0.344 | 0.092±0.014 |
| **syn100** | 82 | 189 | 0.057±0.005 | 0.280±0.150 | 0.049±0.006 | 0.798±0.221 | 0.091±0.010 |
| **real150** | 126 | 250 | 0.055±0.006 | 0.342±0.054 | 0.058±0.006 | 0.884±0.096 | 0.109±0.010 |
| **syn150** | 126 | 286 | 0.053±0.004 | 0.328±0.125 | 0.046±0.003 | 0.646±0.290 | 0.084±0.008 |
| **real200** | 167 | 332 | 0.056±0.004 | 0.340±0.058 | 0.059±0.005 | 0.905±0.129 | 0.111±0.010 |
| **syn200** | 167 | 377 | 0.043±0.009 | 0.360±0.089 | 0.039±0.009 | 0.497±0.274 | 0.071±0.018 |
| **real250** | 209 | 417 | 0.056±0.002 | 0.346±0.016 | 0.061±0.002 | **0.933±0.050** | 0.114±0.003 |
| **syn250** | 209 | 471 | 0.054±0.008 | 0.345±0.086 | 0.039±0.016 | 0.591±0.332 | 0.072±0.033 |
| **real300** | 250 | 499 | 0.057±0.003 | 0.387±0.029 | 0.062±0.002 | 0.817±0.094 | 0.116±0.003 |
| **syn300** | 250 | 568 | 0.050±0.008 | 0.333±0.113 | 0.042±0.007 | 0.592±0.281 | 0.078±0.015 |
| **real350** | 282 | 563 | **0.060±0.006** | 0.376±0.024 | 0.063±0.003 | 0.867±0.085 | 0.117±0.005 |
| **syn350** | 282 | 645 | 0.041±0.007 | 0.380±0.097 | 0.033±0.011 | 0.379±0.297 | 0.059±0.022 |
| **real400** | 312 | 624 | 0.060±0.007 | 0.363±0.018 | **0.063±0.001** | 0.924±0.066 | **0.118±0.003** |
| **syn400** | 312 | 720 | 0.045±0.012 | 0.370±0.040 | 0.039±0.016 | 0.480±0.182 | 0.072±0.028 |

**Synthetic minus real, per scale** (PR-AUC paired across the 5 shared seeds; %Δ = signed `(syn - real) / real`):

| Scale | PR-AUC Δ | PR-AUC %Δ | macro-F1 Δ | macro-F1 %Δ | Precision Δ | Precision %Δ | Recall Δ | Recall %Δ | F1 Δ | F1 %Δ | PR-AUC paired p |
|---|---|---|---|---|---|---|---|---|---|---|---|
| 100 | +0.001 | +1.8% | -0.141 | -33.5% | -0.005 | -9.6% | +0.297 | +59.3% | -0.001 | -1.2% | 0.837 |
| 150 | -0.002 | -3.1% | -0.015 | -4.3% | -0.012 | -21.4% | -0.238 | -26.9% | -0.026 | -23.7% | 0.685 |
| 200 | -0.012 | -22.3% | +0.021 | +6.1% | -0.020 | -34.6% | -0.408 | -45.1% | -0.040 | -35.9% | 0.013 **✱** |
| 250 | -0.002 | -4.1% | -0.002 | -0.5% | -0.022 | -36.1% | -0.343 | -36.7% | -0.042 | -37.1% | 0.636 |
| 300 | -0.007 | -12.4% | -0.054 | -13.9% | -0.020 | -32.5% | -0.225 | -27.5% | -0.038 | -33.0% | 0.093 |
| 350 | -0.019 | -32.0% | +0.003 | +0.9% | -0.029 | -46.7% | -0.488 | -56.3% | -0.058 | -49.5% | 0.023 **✱** |
| 400 | -0.015 | -24.7% | +0.007 | +1.8% | -0.024 | -37.9% | -0.444 | -48.0% | -0.046 | -38.7% | 0.003 **✱** |
| **syn wins / 7** | **1** | – | **3** | – | **0** | – | **1** | – | **0** | – | |

<details><summary>Per-seed values (5 seeds x 14 configs, incl. tuned thresholds)</summary>

**Scale 100**
- `real100`: pr-auc [0.0501, 0.0639, 0.0477, 0.0581, 0.0599], macro-f1 [0.4649, 0.295, 0.5098, 0.3727, 0.4626], precision [0.0474, 0.0512, 0.0586, 0.0608, 0.0517], recall [0.2952, 0.8857, 0.1238, 0.8476, 0.3524], f1 [0.0817, 0.0968, 0.0795, 0.1134, 0.0901]
- `syn100`: pr-auc [0.0544, 0.0568, 0.0646, 0.0569, 0.052], macro-f1 [0.0378, 0.4385, 0.2841, 0.3551, 0.2853], precision [0.0393, 0.0497, 0.0513, 0.0541, 0.0492], recall [1.0, 0.4286, 0.9143, 0.781, 0.8667], f1 [0.0756, 0.0891, 0.0972, 0.1012, 0.0931]
- thresholds — `real100` [0.527, 0.731, 0.55, 0.59, 0.625] · `syn100` [0.159, 0.955, 0.506, 0.172, 0.117]

**Scale 150**
- `real150`: pr-auc [0.0528, 0.0499, 0.0655, 0.0522, 0.0547], macro-f1 [0.3854, 0.3923, 0.2578, 0.3322, 0.3438], precision [0.0618, 0.0595, 0.0487, 0.0593, 0.0625], recall [0.819, 0.7524, 0.9143, 0.9524, 0.981], f1 [0.1149, 0.1103, 0.0924, 0.1117, 0.1176]
- `syn150`: pr-auc [0.0579, 0.0534, 0.0488, 0.0553, 0.0509], macro-f1 [0.1388, 0.3372, 0.3307, 0.3394, 0.4913], precision [0.0415, 0.0452, 0.0484, 0.0481, 0.0464], recall [0.9429, 0.6667, 0.7429, 0.7143, 0.1619], f1 [0.0795, 0.0846, 0.0909, 0.0901, 0.0722]
- thresholds — `real150` [0.969, 0.973, 0.437, 0.144, 0.111] · `syn150` [0.055, 0.049, 0.474, 0.115, 0.971]

**Scale 200**
- `real200`: pr-auc [0.0567, 0.0577, 0.0597, 0.0532, 0.0504], macro-f1 [0.4009, 0.2431, 0.353, 0.3453, 0.3571], precision [0.0569, 0.0503, 0.0627, 0.0623, 0.0629], recall [0.6762, 0.981, 0.9524, 0.9714, 0.9429], f1 [0.105, 0.0957, 0.1176, 0.1171, 0.1179]
- `syn200`: pr-auc [0.0546, 0.0479, 0.0435, 0.0367, 0.0331], macro-f1 [0.3987, 0.4465, 0.2374, 0.2973, 0.4227], precision [0.0505, 0.0323, 0.0439, 0.038, 0.0284], recall [0.581, 0.2095, 0.8476, 0.619, 0.2286], f1 [0.0928, 0.0559, 0.0834, 0.0716, 0.0505]
- thresholds — `real200` [0.587, 0.125, 0.693, 0.358, 0.441] · `syn200` [0.892, 0.771, 0.054, 0.009, 0.208]

**Scale 250**
- `real250`: pr-auc [0.0558, 0.0554, 0.0553, 0.0562, 0.0594], macro-f1 [0.3451, 0.3721, 0.3305, 0.3493, 0.3355], precision [0.0618, 0.0612, 0.0581, 0.0606, 0.0617], recall [0.9619, 0.8571, 0.9333, 0.9238, 0.9905], f1 [0.1162, 0.1142, 0.1094, 0.1137, 0.1161]
- `syn250`: pr-auc [0.0585, 0.0573, 0.0636, 0.049, 0.0423], macro-f1 [0.3283, 0.2406, 0.3485, 0.3272, 0.4784], precision [0.0501, 0.0441, 0.0489, 0.0402, 0.0107], recall [0.781, 0.8476, 0.7048, 0.6, 0.019], f1 [0.0941, 0.0839, 0.0914, 0.0753, 0.0137]
- thresholds — `real250` [0.85, 0.173, 0.531, 0.971, 0.506] · `syn250` [0.886, 0.77, 0.143, 0.014, 0.972]

**Scale 300**
- `real300`: pr-auc [0.0562, 0.0557, 0.0551, 0.0625, 0.0558], macro-f1 [0.392, 0.3828, 0.4203, 0.4006, 0.3407], precision [0.06, 0.0623, 0.0651, 0.063, 0.0616], recall [0.7619, 0.8381, 0.7333, 0.781, 0.9714], f1 [0.1112, 0.1159, 0.1197, 0.1166, 0.1158]
- `syn300`: pr-auc [0.0565, 0.0504, 0.0506, 0.0557, 0.0368], macro-f1 [0.3617, 0.4656, 0.3147, 0.1558, 0.3693], precision [0.0536, 0.0388, 0.0419, 0.0417, 0.0345], recall [0.7524, 0.2095, 0.6571, 0.9238, 0.419], f1 [0.1001, 0.0655, 0.0787, 0.0797, 0.0638]
- thresholds — `real300` [0.982, 0.672, 0.918, 0.461, 0.65] · `syn300` [0.619, 0.97, 0.001, 0.064, 0.093]

**Scale 350**
- `real350`: pr-auc [0.0583, 0.0579, 0.0636, 0.053, 0.0686], macro-f1 [0.4141, 0.362, 0.3702, 0.3837, 0.3511], precision [0.0652, 0.0618, 0.0658, 0.0598, 0.0609], recall [0.7619, 0.9048, 0.9524, 0.7905, 0.9238], f1 [0.1201, 0.1157, 0.1231, 0.1113, 0.1143]
- `syn350`: pr-auc [0.0339, 0.0469, 0.0422, 0.0486, 0.0335], macro-f1 [0.4709, 0.3147, 0.4813, 0.2584, 0.3723], precision [0.0421, 0.0388, 0.021, 0.0421, 0.0232], recall [0.219, 0.6, 0.0476, 0.7714, 0.2571], f1 [0.0707, 0.0728, 0.0292, 0.0798, 0.0426]
- thresholds — `real350` [0.971, 0.714, 0.684, 0.617, 0.86] · `syn350` [0.813, 0.021, 0.84, 0.925, 0.042]

**Scale 400**
- `real400`: pr-auc [0.0693, 0.0624, 0.0532, 0.0602, 0.0526], macro-f1 [0.3605, 0.3525, 0.3939, 0.3606, 0.3492], precision [0.0635, 0.0649, 0.0636, 0.0621, 0.0615], recall [0.9429, 1.0, 0.819, 0.9143, 0.9429], f1 [0.119, 0.122, 0.1181, 0.1162, 0.1155]
- `syn400`: pr-auc [0.0621, 0.0473, 0.032, 0.0479, 0.0352], macro-f1 [0.4358, 0.3675, 0.3685, 0.3289, 0.3492], precision [0.0605, 0.0429, 0.0213, 0.0446, 0.0269], recall [0.5905, 0.5524, 0.2381, 0.6762, 0.3429], f1 [0.1098, 0.0796, 0.0391, 0.0837, 0.0499]
- thresholds — `real400` [0.949, 0.77, 0.94, 0.339, 0.686] · `syn400` [0.989, 0.163, 0.086, 0.043, 0.373]

</details>

**Inference.**
- **Confirms Exp 18: full context does not clear turn-counting.** Only **2 of 14 configs**
  (`real350` 0.060, `real400` 0.060) edge past their source's own position probe (real: 0.058), and
  only by about 3%. **All 7 synthetic configs stay below their own probe** (0.058), same as every
  real config at scales 100-300. 0 of 14 configs clear the majority macro-F1 baseline (0.490).
- **The probe again collapses to one fixed value per source** (real 0.058/0.342/0.063/1.000/0.119;
  syn 0.058/0.461/0.043/0.267/0.074, identical at 4 decimal places across all 7 scales and 5 seeds).
  Same structural cause verified for Exp 18: the test has only 4 distinct `[#ASST,#USR]` depth
  tiers, and every training draw — real or synthetic, any scale — ranks those 4 tiers in the same
  monotone order, so PR-AUC (rank-dependent only) and the threshold-gapped binary metrics land on
  the same value despite genuinely different fitted coefficients each time.
- **The q-only/full-context reversal now replicates on a second, independent test set.** Exp 17
  (q-only, pool A): synthetic won PR-AUC 6/7. Exp 18 (full-context, pool A): synthetic won 2/7. Exp
  19 (q-only, all stories): synthetic won 7/7. Exp 20 (full-context, all stories): synthetic wins
  only **1/7** (a +0.001 tie at scale 100), and **loses significantly at 3 scales** (200, 350, 400,
  all p<0.05, real ahead each time). Real also wins precision 7/7 and F1 7/7 here. The flip is no
  longer a pool-A artefact — it holds under both test constructions tried so far.
- **Real "wins" narrowly, not by over-firing this time.** Unlike the pool-A over-firing pattern
  (Exp 11-17), real's recall here (0.82-0.93) is closer to synthetic's (0.38-0.80) than the
  extreme splits seen before, and real's precision is *also* higher at every scale. This looks like
  a genuine, if small, ranking edge for real under full context on this test — not a
  balance-driven artefact — though absolute PR-AUC (0.041-0.060) is low enough that "genuine edge"
  should be read cautiously.
- **Absolute PR-AUC is not comparable to Exp 18** (floor 0.039 here vs 0.121 there), for the same
  reason as Exp 19 vs Exp 17.

**What more.** `result_exp_20_probs.json` holds per-example test probabilities for all 70 runs.
With Exp 19 and 20 both in hand, the open question from Exp 18 — does the q-only/full-context
reversal hold outside pool A — is answered: yes. What is still unresolved is *why*; the parked
depth-confound hypothesis (synthetic's turn 3 is uniformly positive, real's deeper turns are less
often ambiguous) remains the leading explanation but has not been directly tested.

---

## Cross-experiment synthesis (what's robust vs noise)

**Robust across all multi-seed runs:**
1. **Question-only ≫ full-context** on real data — dialogue history hurts this task. Full-context
   hovers near the position-probe; question-only clears it.
2. **Synthetic ≥ real on PR-AUC — but Exp 15 shows this is a volume effect, not a content
   effect.** Synthetic's PR-AUC edge over real (Exp 8 onward) has always been measured at
   *unequal* training volume (synthetic gets ~3.3× more examples than real at every scale,
   matched on stories not examples). Exp 15 subsampled synthetic down to real's own example
   count and found the reverse: **real's PR-AUC is higher than volume-matched synthetic's at
   all 7 scales (p<0.001)**. The honest claim is "synthetic's *scale* beats real's PR-AUC,"
   not "synthetic *content* ranks better than real content."
   **Exp 16 disagrees, and the disagreement is unresolved.** Matching at the *dialogue* level
   instead (one dialogue per story per source per seed) reverses it again: synthetic beats real on
   PR-AUC at **6 of 7 scales**. So the direction of the PR-AUC comparison depends entirely on what
   you hold equal — examples (Exp 15 → real wins) or dialogues (Exp 16 → synthetic wins). Neither
   measurement is wrong; they answer different questions, and **no PR-AUC direction claim should be
   made in a headline until we decide which matching is the fair one.** Caveat on the Exp 16 side:
   its absolute PR-AUC values are low (0.214-0.280 against a 0.211 floor) on a much smaller
   training volume, so it is the weaker of the two measurements.
   **Exp 17 sharpens the Exp 16 side considerably.** On a test that also includes the `clr_ans`
   user turns, synthetic reaches **1.44-1.48x the PR-AUC floor from scale 250 onward while real
   never exceeds 1.13x**, paired p<0.05 at two scales, and synthetic wins recall and positive-F1
   at 7/7. Crucially, re-scoring Exp 17's saved per-example probabilities on Exp 16's *identical*
   356-example subset gives a mean delta of only **-0.006** - so the separation is produced by
   **which turns are in the test**, not by the val fix and not by training. Exp 15
   (example-matched, real wins) vs Exp 17 (dialogue-matched + fuller test, synthetic wins) is the
   open disagreement.
   **Exp 18 adds a third answer and it is input-mode dependent.** With the *same training rows* as
   Exp 17 but full-context serialization, synthetic wins only **2/7** instead of 6/7 and real takes
   scale 300 significantly. So the syn-vs-real PR-AUC direction depends on the matching unit
   (Exp 15 vs 17) **and** on the input representation (Exp 17 vs 18). No headline direction claim is
   currently supportable; what is robust is the balance/over-firing asymmetry, not the ranking.
   **Exp 19/20 replicate the Exp 17/18 flip on an independently built test set** (all 500 stories,
   not pool A): synthetic wins PR-AUC 7/7 under question-only (Exp 19) and only 1/7 under full
   context (Exp 20, losing significantly at 3 scales). The input-mode dependence is therefore not a
   pool-A artefact - it holds under two separately constructed tests now.
3. **V1 (jitter) is the recipe** — naive full context (V2) hurts; matched-depth (V3) recovers to a tie
   but never beats V1; both full-context recipes ≈ position-probe.
   **Exp 18 is the strongest confirmation yet, and upgrades the claim.** On seven scales, five seeds,
   a leakage-free 645-example test and a proper matched design, **0 of 14 full-context configs beat
   the position probe** and 0 beat the majority macro-F1. Best was `real300` at 0.143 vs a probe at
   0.150 — and the probe is conservative: one-hot depth reaches 0.167 and a depth-only oracle 0.278.
   Full context without positional de-confounding does not merely underperform, it loses to
   turn-counting. Since `convert_data.py` (and therefore jitter) is banned from the Exp 16-18 line,
   **question-only is the only viable input mode for that line of work.**
   **Exp 20 confirms this on the independent all-stories test**, though slightly less starkly: 2 of
   14 configs (`real350`, `real400`) edge past their own position probe by ~3%, all 7 synthetic
   configs stay below theirs. Still no config clears the majority macro-F1 baseline. The verdict
   stands: full context needs positional de-confounding to be viable, and that mechanism is banned
   from this line of work.
4. **Paper-comparison headline** — question-only positive-class **F1 ≈ 0.62–0.65** (synthetic and
   real), reproduced independently across SEVEN scales now: Exp 9 (3 seeds, 100/150), Exp 10
   (5 seeds, 100/150), Exp 11 (5 seeds, 200), Exp 12 (5 seeds, 250/300), Exp 13 (5 seeds, 350/400).
5. **Real over-fires "ambiguous"; synthetic stays balanced — the largest and best-established
   effect in the ledger.** Exp 14 tested this properly (10 seeds, paired by seed within each scale,
   all 7 scales in one run) and it holds **everywhere**: synthetic beats real on **macro-F1 at all 7
   scales** (+0.022 to +0.088; p<0.01 at 6 of 7, p<0.001 at 3) while real beats synthetic on
   **recall at all 7 scales** (+0.048 to +0.123, every one significant) — i.e. real buys recall by
   predicting "ambiguous" far more often, and pays for it in balance. Real question-only recall
   reaches **0.983 ± 0.029** at scale 400 with macro-F1 **0.349**. The same pattern appeared in
   full-context from scale 300 onward in the 5-seed runs (`real300_full` recall 0.936,
   `real400_full` 0.928). Unlike the PR-AUC "trends", this one survived every re-measurement
   (Exp 9/10/11/12/13, then confirmed with significance testing in Exp 14).
   **Note:** earlier versions of this ledger described the gap as *widening with scale*. Exp 14's
   flat, 10-seed measurements do not support a scale dependence — the gap is large and consistent
   **at every scale**, but it does not grow. The apparent widening was the same 5-seed noise that
   produced the phantom PR-AUC trend.
   **Confirmed independent of volume by Exp 15**: subsampling synthetic down to real's own
   example count does not close the gap — volume-matched synthetic still beats real's
   macro-F1 at all 7 scales and stays below real's recall at all 7 — so this is now the
   ledger's most robust finding on *two* independent axes (multi-experiment replication AND
   volume-controlled). See Exp 15 and `QONLY_DEDUP_LABEL_COLLAPSE.md` (not included in this repo) for a plausible
   (not yet confirmed) causal link via real's dedup-driven label noise.
   **Confirmed a third way by Exp 16, on a different test set and a different construction**:
   with a rebuilt 356-example test (base rate 0.211, not 0.38) and one-dialogue-per-story matching,
   real's recall rises monotonically with scale (0.771 → **0.981**) while its macro-F1 *falls*
   (0.319 → **0.187**), and synthetic beats real on macro-F1 at 6/7 scales. The over-firing is now
   the only finding in this ledger reproduced across three independent constructions **and** two
   different test sets — treat it as the headline effect. (Exp 16's thresholded metrics are
   individually untrustworthy, see that section, but the real-vs-synthetic *direction* and real's
   monotonic recall climb are robust to the threshold problem.)
   **Exp 17 revises this: the over-firing was an artefact of the val/test prior mismatch, not a
   property of real data.** Rebuilding val with the test recipe removed it outright - real400
   recall fell from 0.981 +/- 0.015 (Exp 16) to 0.616 +/- 0.235. What remains is a *different*
   defect, **instability**: real250 recall 0.467 +/- 0.374, real300 0.621 +/- 0.350, individual
   seeds spanning 0.11 to 0.99, against synthetic stds a third as large at scale >=300. Real
   training data does not pin down a stable operating point at these volumes; synthetic does.
   Read the original claim above as scoped to runs whose val is not test-shaped - i.e. Exp 9-16.
6. **Real full-context PR-AUC's highest values are both the two newest checkpoints** — 0.474(350),
   0.482(400), clearing the prior 5-checkpoint max (200's 0.462). Two-in-a-row is a weak signal
   (promoted from "not yet robust" below only once a 3rd point confirms direction).

**Not yet robust (need more scale/seeds):**
- **Synthetic question-only PR-AUC vs scale — SETTLED as flat by Exp 14 (moved out of "not yet
  robust" in spirit; kept here as the record of how long it took).** Exp 8 saw a trend, Exp 9/10
  lost it, Exp 11 ruled it out, Exp 12 revived it on a 3-checkpoint monotonic run, Exp 13 broke that
  run. Exp 14 re-measured all 7 scales at 10 seeds in a single kernel: **slope +0.013 per 10× data,
  p=0.43; spread across scales collapsed 0.050 → 0.011**. Every earlier reading was 5-seed sampling
  noise. Treat PR-AUC as **flat in 511–1915 training examples** and stop re-testing it without a
  much larger jump in scale or a larger test set.
- **Real full-context PR-AUC vs scale** — see item 6 above; two-point uptick at 350/400, needs a
  3rd checkpoint before calling direction.
- **Full-context PR-AUC vs scale (synthetic)** — flips sign across runs (Exp 8 up, Exp 9 up mild,
  Exp 10 down, Exp 12 roughly flat 0.419→0.424, Exp 13 roughly flat 0.413→0.416) — still no confirmed
  signal here after 7 scales; this metric has never shown a run longer than 2 checkpoints in one
  direction.

**Known confounds / caveats to fix:**
- Small tests + fp16/cuDNN → wide run-to-run variance; the new 203-ex test helps but doesn't eliminate it.
- The question-only ablation's negative set is **entangled with V1's jitter/hard-negative** (it inherits
  the jitter-selected turns, not all) — so V1-vs-V2 question-only aren't a clean control.
- V3's depth flattening was **partial** (25 unambiguous stories only).
- **A val-tuned threshold does not survive a train/test prior mismatch** (learned the hard way in
  Exp 16). Tuning positive-class F1 on a val set at 39-45% positive and applying it to a test set at
  21.1% positive drove precision to exactly the test base rate in all 14 configs, pushed recall to
  0.73-0.98, and put every trained model *below* the majority baseline on macro-F1. Any future
  construction whose train/val balance is fixed by design (e.g. one positive per sampled dialogue)
  must match the test prior. **Resolved in Exp 17** by rebuilding val with the *test recipe* from
  held-out training stories (13-21% positive against a 14.4% test). Note the fix is to the val
  **construction**, never to the threshold rule: setting a threshold from any test statistic — even
  just its base rate — is leakage. The Exp 8-15 runs are unaffected, their train and test base
  rates are both ≈0.38.
- **Save per-example test probabilities.** **Done in Exp 17** —
  `result_exp_17_probs.json`, 70 runs x 522 examples. It paid for itself immediately:
  it is what established that Exp 17's syn-vs-real separation comes from the test change rather
  than the val change, by re-scoring on Exp 16's exact test subset with no retraining. The
  bootstrap-CI and paired-significance threads are now unblocked at zero compute.

## Open threads (parked, not started)

**Which matching is the fair one — examples or dialogues? (opened by Exp 16.)** Exp 15 matched
synthetic to real on example count and real won PR-AUC 7/7; Exp 16 matched at the dialogue level and
synthetic won 6/7. Both are defensible definitions of "equal footing" and they give opposite answers,
so the PR-AUC direction is currently undetermined rather than known. Deciding this is a *framing*
question first (what claim do we want to make: that the pipeline produces better dialogues, or that
it produces more of them?) and only then a measurement one. Related and cheap: Exp 16's four
thresholded metrics can be recovered with one short re-run that saves per-example test probabilities
and sets the threshold from the test prior — worth doing before any further matched experiment,
since it also unblocks the bootstrap-CI thread below.

**Test-set resolution via bootstrapping — parked, to revisit later.** Every config in this ledger
is scored on the *same* 203-example test set, so test-set sampling error is largely common-mode
(it shifts all numbers together) rather than a source of config-vs-config noise — the seed-to-seed
spread (σ≈0.030) we've been chasing is training nondeterminism, not this. Where test-set size
*does* matter is the absolute numbers: we have never put a confidence interval on e.g. "0.529
PR-AUC," so we don't actually know whether this test set can distinguish 0.518 from 0.529 or only
"clears 0.470." A bootstrap over the 203 examples (needs per-example test probabilities, which the
notebook doesn't currently save) would answer this cheaply — one short re-run, not another 8h job.
Also checked: the Abg-CoQA dev split (`coqa_abg_test.json`, 500 stories) cannot supply more
ambiguous-turn positives — all 107 ambiguous-bearing stories are already annotated (0 unannotated
remain); relaxing the quality filter would recover at most ~14 more (92 → ~106 ceiling). Enlarging
the positive class is a dead end; the open question is purely how tight a confidence interval the
existing 78 positives support.

## Provenance
Every run wrote raw result files (`result_exp_<N>.{json,md}`, and from Exp 14 on `_timing.csv`,
from Exp 17 on `_probs.json`). They are not included in this repo; every number from them is in
this ledger, with per-seed values in each experiment's toggle. Exp 6 has no
surviving raw file (its `results/` output was overwritten by Exp 7's run before being saved) — its
numbers here are sourced from the run log only.

- Early runs (Exp 1–5): commits `7062b73` → `f174982` → `7bef50c` → `519a6ce` → `f9de869`.
- This-session runs (Exp 6–9): Kaggle kernels `…-modernbert` v11 (3×2, Exp 6, no surviving raw
  file), v12 (V3, Exp 7 → `result_exp_7.*`), the `…-scaling-new-test` kernel (Exp 8 →
  `result_exp_8.*`), and v14 (Exp 9 → `result_exp_9.*`).
- Exp 10: Kaggle kernel `…-modernbert` v15 (5-seed re-run of Exp 9's identical 8-config grid,
  `SEEDS=[42,43,44,45,46]`) → `result_exp_10.*`.
- Exp 11: Kaggle kernel `…-modernbert` v16 (new single-scale notebook design, `TRAIN_SCALE="200"`,
  4 configs × 5 seeds, every metric now records per-seed values not just PR-AUC) → `result_exp_11.*`.
- Exp 12: Kaggle kernel `…-modernbert` v17 (multi-scale notebook design, `TRAIN_SCALES=["250","300"]`
  trained together in one run, 8 configs × 5 seeds) → `result_exp_12.*`.
- Exp 13: Kaggle kernel `…-modernbert` v18 (`TRAIN_SCALES=["350","400"]` trained together in one run,
  8 configs × 5 seeds) → `result_exp_13.*`.
- Exp 14: Kaggle kernel `clarifigraph-ambiguity-qonly-10seed` v1 (separate notebook
  `kaggle_qonly/ambiguity_modernbert_qonly.ipynb`; all 7 scales × {synthetic, real} × question-only
  × 10 seeds = 140 trainings, seed-major, 8.52h) → `result_exp_14.{json,md}` +
  `result_exp_14_timing.csv`.
- Exp 15: Kaggle kernel `clarifigraph-ambiguity-volume-matched` v1 (separate notebook
  `kaggle_matched/ambiguity_modernbert_matched.ipynb`; synthetic only, volume-matched to real's
  own per-scale/per-mode example count, 7 scales × {full, question-only} × 5 seeds = 70
  trainings, seed-major, 2.51h) → `result_exp_15.{json,md}` + `result_exp_15_timing.csv`.
- Exp 16: Kaggle kernel `clarifigraph-ambiguity-qonly-matched` v1 (spec `matched_setup.md`;
  builders `build_qonly_test.py` + `build_qonly_pools.py` → Kaggle dataset
  `clarifigraph-qonly-matched-data`; notebook
  `notebooks/qonly/train_qonly.ipynb`; **rebuilt 356-example test**,
  one dialogue per story per seed, 7 scales × {real, syn} × 5 seeds = 70 trainings, seed-major,
  2.43h) → `result_exp_16.{json,md}` + `result_exp_16_timing.csv` +
  `result_exp_16_length_histogram.png`. Note: this experiment does **not** share Exp 8–15's
  203-example test set, so its numbers are not comparable to theirs and it is deliberately absent
  from `../exp1-15/scaling_curve.md`'s master stacked table.
- Exp 17: Kaggle kernel `clarifigraph-ambiguity-qonly-matched` **v2** (same spec file, "Revision for
  Exp 17"; builders re-run to add `clr_ans` to the test and to emit `real_val_pool.jsonl` /
  `syn_val_pool.jsonl`; Kaggle dataset `clarifigraph-qonly-matched-data` v2; **rebuilt
  522-example test**, val from the test recipe, 7 scales × {real, syn} × 5 seeds = 70 trainings,
  2.37h) → `result_exp_17.{json,md}` + `result_exp_17_timing.csv` +
  `result_exp_17_probs.json` (per-example test probabilities, 70 runs × 522 examples) +
  `result_exp_17_length_histogram.png`. Its 522-example test is a **superset** of Exp 16's 356 —
  Exp 16 numbers are recoverable from the saved probabilities, but the two experiments' headline
  PR-AUC values are **not** directly comparable (floor 0.211 vs 0.144). Also absent from
  `../exp1-15/scaling_curve.md` for the same reason as Exp 16.
- Exp 18: Kaggle kernel `clarifigraph-ambiguity-fullctx-matched` v1 (builders
  `build_fullctx_test.py` + `build_fullctx_pools.py` → Kaggle dataset
  `clarifigraph-fullctx-matched-data`; notebook
  `notebooks/fullctx/train_fullctx.ipynb`; **full-context
  serialization**, 645-example test, position probe reinstated, 7 scales × {real, syn} × 5 seeds =
  70 trainings, 2.66h) → `result_exp_18.{json,md}` + `result_exp_18_timing.csv` +
  `result_exp_18_probs.json` + `result_exp_18_length_histogram.png`. Training rows are the same
  occurrences as Exp 17, so the two are directly attributable to serialization — but their
  **absolute PR-AUC is not comparable** (floors 0.144 vs 0.121). Absent from `../exp1-15/scaling_curve.md`
  for the same reason as Exp 16/17.
- Exp 19: Kaggle kernel `clarifigraph-ambiguity-qonly-matched` **v3** (same notebook as Exp 17;
  new builder `build_qonly_test_all.py`, Exp 17's `build_qonly_test.py` untouched → Kaggle dataset
  `clarifigraph-qonly-all-matched-data`, a full copy of the Exp 17 pools/val files plus
  the new all-stories test; training/val pools reused unchanged; **2,095-example test built from
  all 500 `coqa_abg_test.json` stories** (vs Exp 17's 82-story pool A), 7 scales × {real, syn} ×
  5 seeds = 70 trainings, 3.10h) → `result_exp_19.{json,md}` + `result_exp_19_timing.csv` +
  `result_exp_19_probs.json` + `result_exp_19_length_histogram.png`. **Absolute PR-AUC is not
  comparable to Exp 17** (floor 0.048 vs 0.144). Absent from `../exp1-15/scaling_curve.md` for the same
  reason as Exp 16-18.
- Exp 20: Kaggle kernel `clarifigraph-ambiguity-fullctx-matched` **v2** (same notebook as Exp 18;
  new builder `build_fullctx_test_all.py`, Exp 18's `build_fullctx_test.py` untouched → Kaggle
  dataset `clarifigraph-fullctx-all-matched-data`, same copy-plus-new-test pattern as
  Exp 19; **2,674-example all-stories test**, full-context serialization, position probe
  reinstated, 7 scales × {real, syn} × 5 seeds = 70 trainings, 3.40h) →
  `result_exp_20.{json,md}` + `result_exp_20_timing.csv` + `result_exp_20_probs.json` +
  `result_exp_20_length_histogram.png`. Training rows identical to Exp 19 (only serialization
  differs), so directly attributable; **absolute PR-AUC not comparable to Exp 18**
  (floor 0.039 vs 0.121). Absent from `../exp1-15/scaling_curve.md` for the same reason as Exp 16-19.
