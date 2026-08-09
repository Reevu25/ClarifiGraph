# ClarifiGraph — Ambiguity Detection: Scaling Curve (cumulative)

The **plottable** companion to `RESULTS_EXP.md`. One row per `(scale, source, input)` —
stack a new block here every time a new scale checkpoint finishes (100, then 150, then 200, …)
instead of hunting across experiment sections for the numbers. `RESULTS_EXP.md` stays the
narrative/noise history (multiple trials per scale, inference, what-more-to-try);
this file stays the clean data source for a scaling-curve plot.

## Scaling convention — always plot / label by ATTEMPTED, not working

Two numbers exist at every checkpoint and they mean different things:

- **Attempted** = how many story ids were fed into Stage 1 (`run.py --limit N`, the MAIN
  combined id list slice — see `PIPELINE_RUNBOOK.md` Stage 0/1). This is the number we *chose*
  and *control* — it's what "scaling the pipeline" means, it's reproducible from the id-slice
  file alone (`scale_ids/<N>.txt`), and it's what the `synN`/`realN` Kaggle filename tags use.
  **This is the x-axis for every scaling plot, and the number to say out loud ("the 200 run").**
- **Working / usable** = how many of those attempted stories actually survived the full
  pipeline and produced at least one ambiguous relation (`outputs/collapsed_datasets/` — a
  non-empty `collapsed_dataset_<id>.json`). This is *smaller*, not fully predictable in
  advance, and is what actually becomes training data — always report it too, but as a
  secondary/parenthetical figure keyed to its attempted number, never as the primary axis
  (attempted is the reproducible, comparable quantity across runs).

**Rule of thumb so far**: working ≈ 80–83% of attempted (79/100, 127/150, ~166–168/200) —
useful for a rough estimate before a new batch finishes, not exact.

**Columns in the result tables below.** `pr_auc` = headline metric (threshold-free); `f1_pos` =
positive-class F1 @ val-tuned threshold (the paper-comparison number); `macro_f1` = balance
across both classes (low = model over-fires "ambiguous", wrecking the negative class). All ±
are std over `seeds`.

---

## Pipeline-progress ledger (attempted → working, independent of Kaggle training)

Tracks every scale checkpoint the KG-extraction + dialogueGen pipeline has reached so far —
updated as soon as Stages 1–2 finish for a new attempted count, **before** any Kaggle training
run exists for it (the result tables below only get a row once Stage 3 has actually trained on
that scale).

| Attempted | Extracted (Stage 1) | Collapsed-dataset files (Stage 2) | Working (non-empty) | Relations | Notes |
|---|---|---|---|---|---|
| 100 | 100/100 | 100 | **79** | 213 | — |
| 150 | 150/150 | 150 | **127** | 351 | — |
| 200 | 200/200 | 196/200 (as of this update) | **166–168** (2 stories retrying) | 446+ | 4 stories permanently unrecoverable — see below |

**Scale 200's 4 permanent gaps**: `33cusnvvnncx50c8oskdbkhinmz88p`, `3p59jyt76lk5h527b9m7sp02fzkt2o`,
`3rxpczqmqpbunfy585nmonb8x5q1ga`, `3w92k5rlwuhctupjynokrerzwu05vq` fail Step 2a with
`"Story ID '...' is not numeric, so it cannot index into CoQA data"` — these ids aren't in the
standard numeric-indexed CoQA train set, so Step 2a's shared-context-edge lookup can't run, and
(unlike a normal "no neutral edges" degrade-to-K=0) the whole story is skipped. This is a real
pipeline bug (Step 2a should degrade gracefully here, not abort the story) — not yet fixed. A
few other stories at 200 hit a **transient** OpenRouter routing error
(`"No allowed providers are available... requested ['deepseek'], available ['nvidia']"`) —
those *are* recoverable by simply re-running Stage 2 targeted at just those ids (5 of 7 recovered
on the first retry).

---

## Scale 100 (attempted) — 79 working stories

*(source: Exp 10, Kaggle kernel v15, 5 seeds, new 203-example leakage-free test, base rate 0.38)*

| Source | Input | seeds | pr_auc | precision_pos | recall_pos | f1_pos | macro_f1 |
|---|---|---|---|---|---|---|---|
| Synthetic (V1) | Full context | 5 | 0.440 ± 0.051 | 0.448 ± 0.077 | 0.538 ± 0.263 | 0.446 ± 0.079 | 0.490 ± 0.065 |
| Synthetic (V1) | Question-only | 5 | 0.508 ± 0.031 | 0.484 ± 0.009 | 0.864 ± 0.033 | 0.620 ± 0.014 | 0.391 ± 0.021 |
| Real Abg-CoQA | Full context | 5 | 0.426 ± 0.030 | 0.408 ± 0.042 | 0.600 ± 0.175 | 0.475 ± 0.062 | 0.493 ± 0.050 |
| Real Abg-CoQA | Question-only | 5 | 0.508 ± 0.048 | 0.491 ± 0.007 | 0.904 ± 0.068 | 0.636 ± 0.021 | 0.389 ± 0.033 |

Baselines (single-shot, scale-independent): majority 0.384 · position-probe 0.470.

## Scale 150 (attempted) — 127 working stories

*(source: Exp 10, Kaggle kernel v15, 5 seeds, same test as above)*

| Source | Input | seeds | pr_auc | precision_pos | recall_pos | f1_pos | macro_f1 |
|---|---|---|---|---|---|---|---|
| Synthetic (V1) | Full context | 5 | 0.399 ± 0.029 | 0.384 ± 0.008 | 0.818 ± 0.095 | 0.520 ± 0.018 | 0.390 ± 0.054 |
| Synthetic (V1) | Question-only | 5 | 0.530 ± 0.031 | 0.494 ± 0.009 | 0.848 ± 0.079 | 0.623 ± 0.022 | **0.422 ± 0.053** |
| Real Abg-CoQA | Full context | 5 | 0.443 ± 0.040 | 0.393 ± 0.015 | 0.838 ± 0.112 | 0.533 ± 0.026 | 0.401 ± 0.077 |
| Real Abg-CoQA | Question-only | 5 | 0.522 ± 0.017 | 0.493 ± 0.003 | **0.973 ± 0.024** | **0.654 ± 0.007** | 0.348 ± 0.020 |

Baselines: majority 0.384 · position-probe 0.470.

## Scale 200 (attempted) — 166–168 working stories

*(Stages 1–2 complete, see the pipeline-progress ledger above. Stage 3 — build training data +
train on Kaggle — not yet run. Append the results table here per `PIPELINE_RUNBOOK.md`
Stage 3.6 once that grid finishes.)*

---

## Reading the curve so far (100 → 150)

- **PR-AUC scaling is not yet a confirmed trend** — three independent multi-seed trials at
  100→150 (Exp 8, 9, 10) disagree on magnitude, and full-context even flipped sign between
  trials. Treat any 100→150 PR-AUC delta as noise until a much larger jump (e.g. →300+) is
  tested. Full trial history: `RESULTS_EXP.md` Exp 8–10.
- **Positive-F1 (question-only) is stable across scale**: ~0.62 (synthetic) / ~0.64–0.65 (real)
  at both 100 and 150 — this is the reproducible, paper-comparable number, not PR-AUC.
- **Real's recall-vs-balance trade-off sharpens with scale**: real question-only recall climbs
  100→150 (0.904→0.973) while macro-F1 drops (0.389→0.348) — real increasingly over-fires
  "ambiguous." Synthetic question-only keeps the best macro-F1 at 150 (0.422, the best in the
  whole grid) — the more balanced detector.
- **Question-only ≫ full-context holds at every scale so far** — full-context sits at/below the
  position-probe baseline (0.470) at both 100 and 150; only question-only clears it.

## Provenance
- Scale 100/150 rows: `results_scaling_metrics_5seed/results.json` (Exp 10, commit `b597a96`).
- Training data snapshots: `data_scaling/{syn,real}{100,150}_{train,val}.jsonl` (committed).
