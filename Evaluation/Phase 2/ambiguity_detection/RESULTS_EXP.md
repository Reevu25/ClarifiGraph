# ClarifiGraph — Ambiguity Detection: Experiment Ledger

Every experiment we ran, in **chronological order**. For each: what we were testing, the results in
a table, what we inferred, and what to try next. Multi-seed detail (per-seed values) follows each
main table. Read top-to-bottom to follow the whole story.

**Task.** Per-turn binary classification — is a user turn *ambiguous* (needs clarification) or not —
with **ModernBERT-base**, class-weighted CE, `sdpa`, fp16, best checkpoint by **val PR-AUC**.
**Headline metric = PR-AUC** (threshold-free, positive-class-focused). We also report a val-tuned
threshold for precision/recall/F1.

**How to read the numbers**
- **PR-AUC** — area under precision-recall; **compare to the base rate** (a random/constant model
  scores ≈ base rate). Higher = better ranking of ambiguous turns.
- **± is std over 3 seeds** (from v10 onward). **Read the bands:** if two configs' ±bands overlap,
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
`SCALING_CURVE.md`'s pipeline-progress ledger for why retrying was stopped there).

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

Baselines: majority 0.384 · position-probe 0.470. Raw values in `results_exp/result_exp_14.json`;
per-training wall-clock in `results_exp/result_exp_14_timing.csv`.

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

Full per-scale full-context table and all per-seed values: `results_exp/result_exp_15.{json,md}`.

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
  connected to `QONLY_DEDUP_LABEL_COLLAPSE.md`'s finding that ~23% of real's question-only training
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
`QONLY_DEDUP_LABEL_COLLAPSE.md` a more urgent next step than it looked before this experiment — it's
now a plausible causal candidate for the ledger's most robust finding, not just a data-quality
footnote.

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
3. **V1 (jitter) is the recipe** — naive full context (V2) hurts; matched-depth (V3) recovers to a tie
   but never beats V1; both full-context recipes ≈ position-probe.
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
   volume-controlled). See Exp 15 and `QONLY_DEDUP_LABEL_COLLAPSE.md` for a plausible
   (not yet confirmed) causal link via real's dedup-driven label noise.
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

## Open threads (parked, not started)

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
Raw fetched `results.json`/`results.md` per experiment live in `results_exp/result_exp_<N>.{json,md}`
(one consolidated folder — was scattered across `results/`, `results_scaling/`,
`results_scaling_metrics/`, `results_scaling_metrics_5seed/` before being merged). Exp 6 has no
surviving raw file (its `results/` output was overwritten by Exp 7's run before being saved) — its
numbers here are sourced from the run log only.

- Early runs (Exp 1–5): commits `7062b73` → `f174982` → `7bef50c` → `519a6ce` → `f9de869`.
- This-session runs (Exp 6–9): Kaggle kernels `…-modernbert` v11 (3×2, Exp 6, no surviving raw
  file), v12 (V3, Exp 7 → `result_exp_7.*`), the `…-scaling-new-test` kernel (Exp 8 →
  `result_exp_8.*`), and v14 (Exp 9 → `result_exp_9.*`). Full narrative in
  `worklog-temp/session-03.md` + `research-03.md`.
- Exp 10: Kaggle kernel `…-modernbert` v15 (5-seed re-run of Exp 9's identical 8-config grid,
  `SEEDS=[42,43,44,45,46]`) → `result_exp_10.*`.
- Exp 11: Kaggle kernel `…-modernbert` v16 (new single-scale notebook design, `TRAIN_SCALE="200"`,
  4 configs × 5 seeds, every metric now records per-seed values not just PR-AUC) → `result_exp_11.*`.
- Exp 12: Kaggle kernel `…-modernbert` v17 (multi-scale notebook design, `TRAIN_SCALES=["250","300"]`
  trained together in one run, 8 configs × 5 seeds) → `result_exp_12.*`.
- Exp 13: Kaggle kernel `…-modernbert` v18 (`TRAIN_SCALES=["350","400"]` trained together in one run,
  8 configs × 5 seeds) → `result_exp_13.*`.
- Exp 14: Kaggle kernel `clarifigraph-ambiguity-qonly-10seed` v1 (separate notebook
- Exp 15: Kaggle kernel `clarifigraph-ambiguity-volume-matched` v1 (separate notebook
  `kaggle_matched/ambiguity_modernbert_matched.ipynb`; synthetic only, volume-matched to real's
  own per-scale/per-mode example count, 7 scales × {full, question-only} × 5 seeds = 70
  trainings, seed-major, 2.51h) → `result_exp_15.{json,md}` + `result_exp_15_timing.csv`.
  `kaggle_qonly/ambiguity_modernbert_qonly.ipynb`; all 7 scales × {synthetic, real} × question-only
  × 10 seeds = 140 trainings, seed-major, 8.52h) → `result_exp_14.{json,md}` +
  `result_exp_14_timing.csv`.
