# ClarifiGraph — Ambiguity Detection: Scaling Curve (cumulative)

The **plottable** companion to `RESULTS_EXP.md`. One row per `(scale, source, input)` —
stack a new block here every time a new scale checkpoint finishes (100, then 150, then 200, …)
instead of hunting across experiment sections for the numbers. `RESULTS_EXP.md` stays the
narrative/noise history (multiple trials per scale, inference, what-more-to-try);
this file stays the clean data source for a scaling-curve plot.

**Convention:** `scale` = the **attempted** story count (Stage-1/2 batch size), matching the
`synN`/`realN` Kaggle filename tags — not the *working* count (stories that actually yielded
an ambiguous relation), which is smaller and noted separately per row. When a scale has been
re-run multiple times (more seeds, re-run for noise-checking), this table carries the **most-
seeded / most-recent** trial only — see `RESULTS_EXP.md` for the full trial history and why
earlier trials at the same scale disagreed.

**Columns.** `pr_auc` = headline metric (threshold-free); `f1_pos` = positive-class F1 @
val-tuned threshold (the paper-comparison number); `macro_f1` = balance across both classes
(low = model over-fires "ambiguous", wrecking the negative class). All ± are std over `seeds`.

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

## Scale 200 (attempted) — TBD working stories

*(not yet run — append here per PIPELINE_RUNBOOK.md Stage 3.6 once the next batch's grid finishes)*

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
