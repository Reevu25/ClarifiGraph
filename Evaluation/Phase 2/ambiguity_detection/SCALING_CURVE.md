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

**Rule of thumb so far**: working ≈ 78–85% of attempted (82/100, 126/150, 167/200, 210/250,
251/300, 284/350, 314/400 — recomputed from live `outputs/`, see the ledger below) — useful for a
rough estimate before a new batch finishes, not exact.

**Columns in the result tables below.** `pr_auc` = headline metric (threshold-free); `f1_pos` =
positive-class F1 @ val-tuned threshold (the paper-comparison number); `macro_f1` = balance
across both classes (low = model over-fires "ambiguous", wrecking the negative class). All ±
are std over `seeds`.

---

## Question-only, 10 seeds, ONE kernel run — THE AUTHORITATIVE CURVE (Exp 14)

**Use this table, not the 5-seed one below, for any question-only claim.** All 7 scales trained
together in a single kernel at 10 seeds (140 trainings, 8.52h), so no cross-run offset is possible
and the error bar is ~0.005–0.011 instead of ~0.013. The 5-seed master table further down is kept
as the historical record — its question-only column is **superseded** by this one.

| Row | n train (q-only) | PR-AUC | Precision | Recall | F1 | macro-F1 |
|---|---|---|---|---|---|---|
| **syn_100** | 511 | 0.522±0.031 | 0.490±0.016 | 0.768±0.107 | 0.595±0.038 | 0.442±0.048 |
| **syn_150** | 789 | 0.525±0.024 | 0.498±0.009 | 0.836±0.067 | 0.624±0.023 | **0.444±0.027** |
| **syn_200** | 996 | 0.519±0.018 | 0.496±0.010 | 0.889±0.035 | 0.636±0.009 | 0.411±0.041 |
| **syn_250** | 1300 | 0.518±0.019 | 0.489±0.005 | 0.892±0.043 | 0.631±0.013 | 0.390±0.027 |
| **syn_300** | 1516 | 0.529±0.028 | 0.485±0.011 | 0.831±0.074 | 0.611±0.026 | 0.410±0.032 |
| **syn_350** | 1773 | 0.528±0.015 | 0.491±0.010 | 0.868±0.024 | 0.627±0.012 | 0.410±0.028 |
| **syn_400** | 1915 | 0.529±0.034 | 0.501±0.015 | 0.860±0.064 | 0.632±0.016 | 0.436±0.054 |
| **real_100** | 138 | 0.529±0.031 | 0.484±0.004 | 0.888±0.059 | 0.626±0.016 | 0.376±0.035 |
| **real_150** | 226 | 0.528±0.030 | 0.492±0.004 | 0.956±0.079 | 0.649±0.023 | 0.355±0.036 |
| **real_200** | 297 | 0.541±0.017 | 0.495±0.006 | 0.967±0.058 | 0.654±0.012 | 0.355±0.046 |
| **real_250** | 370 | **0.542±0.014** | 0.490±0.004 | 0.955±0.043 | 0.648±0.013 | 0.353±0.023 |
| **real_300** | 442 | 0.515±0.020 | 0.491±0.006 | 0.953±0.041 | 0.648±0.014 | 0.359±0.021 |
| **real_350** | 519 | 0.527±0.033 | 0.493±0.008 | 0.916±0.048 | 0.641±0.013 | 0.388±0.040 |
| **real_400** | 575 | 0.530±0.020 | 0.495±0.004 | **0.983±0.029** | **0.658±0.005** | 0.349±0.033 |

Baselines: majority PR-AUC 0.384 · position-probe PR-AUC 0.470. Every config clears both.

**The curve is flat.** PR-AUC vs log10(training size), regressed on per-seed values:
synthetic slope **+0.013 per 10× data (p=0.43)**, real **−0.006 (p=0.69)**. Paired largest-vs-smallest:
synthetic 400−100 = +0.007 (p=0.56, 6/10 seeds positive); real +0.001 (p=0.91, 5/10). Synthetic PR-AUC
spans just **0.518–0.529** across a 3.7× range of training data.

**What changed vs the 5-seed numbers, and why.** Synthetic q-only spread across the 7 scales was
**0.050** in the old data and is **0.011** here — a 4.7× collapse. Exp 12's headline 0.558 peak at
scale 300 re-measures as 0.529. The cause was **seed count, not run structure**: the old-vs-new
deltas show no systematic per-kernel offset, matching the earlier finding that within-run and
between-run adjacent-scale deltas were the same size (0.0202 vs 0.0226). Single-run training removed
a *potential* confound and remains the right design; the variance reduction came from 10 seeds.

**The one large, significant effect** is synthetic-vs-real balance, and it does **not** vary with
scale: paired by seed, synthetic wins macro-F1 at all 7 scales (+0.022…+0.088, p<0.01 at 6/7) and
real wins recall at all 7 (+0.048…+0.123, all significant). Real buys recall by over-predicting
"ambiguous" — 0.983 recall at scale 400 against 0.349 macro-F1.

Source: `results_exp/result_exp_14.{json,md}`; per-training timings in
`results_exp/result_exp_14_timing.csv`.

---

## Master stacked table — every scale, one row each (append here as new scales land)

> **Superseded for question-only by the Exp 14 table above** (5 seeds, and each scale measured in
> a different kernel run). Kept as the historical record and as the only source for **full-context**
> numbers, which Exp 14 did not re-run.

**The canonical view.** Rows = `{source}_{scale}`; columns = the two input conditions
(**Full context**, **Question-only**), each expanded into its 5 metrics (PR-AUC,
Precision, Recall, F1, macro-F1). All cells are **mean ± std over 5 seeds**; per-seed values
live in `RESULTS_EXP.md`'s per-experiment `<details>` blocks and `results_exp/result_exp_<N>.json`.
When a new scale finishes (per `PIPELINE_RUNBOOK.md` Stage 3.6), add its `synN`/`realN` rows here
in the same format — do not reshuffle existing rows.

| Row | **Full context** | | | | | **Question-only** | | | | |
|---|---|---|---|---|---|---|---|---|---|---|
| | PR-AUC | Precision | Recall | F1 | macro-F1 | PR-AUC | Precision | Recall | F1 | macro-F1 |
| **syn_100** | 0.440±0.051 | 0.448±0.077 | 0.538±0.263 | 0.446±0.079 | 0.490±0.065 | 0.508±0.031 | 0.484±0.009 | 0.864±0.033 | 0.620±0.014 | 0.391±0.021 |
| **syn_150** | 0.399±0.029 | 0.384±0.008 | 0.818±0.095 | 0.520±0.018 | 0.390±0.054 | 0.530±0.031 | 0.494±0.009 | 0.848±0.079 | 0.623±0.022 | 0.422±0.053 |
| **syn_200** | 0.403±0.015 | 0.384±0.011 | 0.787±0.066 | 0.515±0.016 | 0.411±0.044 | 0.509±0.019 | 0.497±0.012 | 0.869±0.031 | 0.632±0.011 | 0.424±0.039 |
| **syn_250** | 0.419±0.038 | 0.396±0.013 | 0.769±0.023 | 0.523±0.011 | 0.450±0.033 | 0.538±0.029 | 0.486±0.004 | 0.861±0.036 | 0.622±0.011 | 0.401±0.023 |
| **syn_300** | 0.424±0.031 | 0.395±0.007 | 0.785±0.064 | 0.525±0.011 | 0.439±0.040 | **0.558±0.024** | 0.491±0.005 | 0.835±0.042 | 0.618±0.009 | 0.425±0.034 |
| **syn_350** | 0.413±0.023 | 0.394±0.004 | 0.769±0.082 | 0.520±0.020 | 0.443±0.027 | 0.520±0.033 | 0.496±0.014 | 0.824±0.127 | 0.616±0.050 | **0.441±0.027** |
| **syn_400** | 0.416±0.017 | 0.385±0.016 | 0.762±0.063 | 0.510±0.018 | 0.422±0.050 | 0.551±0.023 | 0.492±0.009 | 0.848±0.029 | 0.622±0.008 | 0.422±0.035 |
| **real_100** | 0.426±0.030 | 0.408±0.042 | 0.600±0.175 | 0.475±0.062 | 0.493±0.050 | 0.508±0.048 | 0.491±0.007 | 0.904±0.068 | 0.636±0.021 | 0.389±0.033 |
| **real_150** | 0.443±0.040 | 0.393±0.015 | 0.838±0.112 | 0.533±0.026 | 0.401±0.077 | 0.522±0.017 | 0.493±0.003 | 0.973±0.024 | 0.654±0.007 | 0.348±0.020 |
| **real_200** | 0.462±0.034 | 0.457±0.060 | 0.562±0.323 | 0.445±0.089 | 0.460±0.113 | 0.513±0.038 | 0.492±0.005 | 0.976±0.048 | **0.654±0.016** | 0.342±0.018 |
| **real_250** | 0.439±0.012 | 0.400±0.027 | 0.772±0.109 | 0.523±0.024 | 0.435±0.095 | 0.542±0.016 | 0.498±0.009 | **0.968±0.033** | 0.658±0.003 | 0.370±0.049 |
| **real_300** | 0.427±0.047 | 0.390±0.014 | **0.936±0.041** | 0.550±0.012 | 0.342±0.062 | 0.516±0.013 | 0.491±0.003 | 0.944±0.055 | 0.645±0.016 | 0.362±0.029 |
| **real_350** | **0.474±0.061** | 0.409±0.022 | 0.785±0.140 | 0.532±0.021 | 0.444±0.095 | 0.542±0.031 | 0.488±0.008 | 0.928±0.050 | 0.639±0.017 | 0.364±0.027 |
| **real_400** | **0.482±0.032** | 0.399±0.025 | 0.928±0.085 | 0.555±0.007 | 0.358±0.098 | 0.498±0.027 | 0.491±0.004 | 0.965±0.026 | 0.650±0.006 | 0.346±0.028 |

Baselines (single-shot, scale-independent, same for every row): majority PR-AUC 0.384 ·
position-probe PR-AUC 0.470.

Source: `syn_100`/`real_100`, `syn_150`/`real_150` ← Exp 10 (`result_exp_10.json`);
`syn_200`/`real_200` ← Exp 11 (`result_exp_11.json`); `syn_250`/`real_250`, `syn_300`/`real_300` ←
Exp 12 (`result_exp_12.json`); `syn_350`/`real_350`, `syn_400`/`real_400` ← Exp 13
(`result_exp_13.json`).

---

## Pipeline-progress ledger (attempted → working, independent of Kaggle training)

Tracks every scale checkpoint the KG-extraction + dialogueGen pipeline has reached so far —
updated as soon as Stages 1–2 finish for a new attempted count, **before** any Kaggle training
run exists for it (the result tables below only get a row once Stage 3 has actually trained on
that scale).

| Attempted | Extracted (Stage 1) | Collapsed-dataset files present (Stage 2) | Working (non-empty) | Relations | Missing — permanent bug | Missing — still-open |
|---|---|---|---|---|---|---|
| 100 | 100/100 | 100/100 | **82** | 229 | 0 | 0 |
| 150 | 150/150 | 149/150 | **126** | 349 | 1 | 0 |
| 200 | 200/200 | 196/200 | **167** | 451 | 4 | 0 |
| 250 | 250/250 | 244/250 | **210** | 559 | 6 | 0 |
| 300 | 300/300 | 292/300 | **251** | 682 | 8 | 0 |
| 350 | 350/350 | 330/350 | **284** | 777 | 9 | 11 |
| **400** | **400/400** | **368/400** | **314** | **849** | 9 | **23** |

Recomputed directly from live `outputs/collapsed_datasets/` (per-scale id slice × file
existence/content), 2026-08-16 — this is the authoritative method (`make_scale_ids.py`'s sanity
check uses the same logic). Minor drift vs. earlier-recorded values for 100/150/200 (previously
79/127/168 working) is expected: a few early-batch stories got incidentally touched by later
targeted `--story-ids` retries and their Step-4 output changed. Does **not** retroactively change
what the frozen `data_scaling/` files used for Exp 10–12 training actually contained — those
per-scale detail sections below are historical training-data records, left as-is.

**Permanently unrecoverable stories (growing list, do not retry — not worth the time, see below).**
9 known so far, discovered incrementally as the attempted count grew (4 at scale 200, 4 more
between 200→300, 1 more between 300→400): `3w92k5rlwuhctupjynokrerzwu05vq`,
`3rxpczqmqpbunfy585nmonb8x5q1ga`, `3p59jyt76lk5h527b9m7sp02fzkt2o`, `33cusnvvnncx50c8oskdbkhinmz88p`,
`30x31n5d63qt78kwzoawo2nep6sasl`, `3dip6yhapcsee1mz1v6d3ud4yrg8eb`, `3s4aw7t80bir169p6e34zdnj505l4k`,
`34j10vatjfyw0aohj8d4a0wwjhgiqt`, `39o5d9o87tsdg6wftn5mmp5qwmbc3f`
— all fail Step 2a with `"Story ID '...' is not numeric, so it cannot index into CoQA data"`. These
ids aren't in the standard numeric-indexed CoQA train set, so Step 2a's shared-context-edge lookup
can't run, and (unlike a normal "no neutral edges" degrade-to-K=0) the whole story is skipped. This
is a real pipeline bug (Step 2a should degrade gracefully here, not abort the story) — not yet
fixed. Since the count keeps growing roughly proportionally with attempted scale (4→8→9 from
200→300→400), expect a few more at each future checkpoint; **don't spend retry time on these**,
they fail identically every time regardless of network conditions.

At 300, **32 other stories** genuinely hit a **transient** OpenRouter routing/connection error
(provider 404s + a real internet outage during the run) — all 32 recovered cleanly after 1–2
retry passes (`--story-ids <failed ones>`; 2 needed a second targeted pass after the first
unrestricted re-run), confirming this whole class of failure is safe to just retry, not a real
data problem — distinct from the permanent ones above.

At 400, **55 stories** failed the initial unrestricted run: 9 permanent (above) + 46 transient. A
first targeted retry of the 46 recovered 16 (→30 still failing); a second targeted retry of a
follow-on OpenRouter routing bug (provider-pin + default-model fallback mismatch, see
`PIPELINE_RUNBOOK.md`) recovered more, leaving **23 still-open**. Unlike the 300-scale batch, these
23 were **not** chased to zero — retrying is not free (minutes per story, no guarantee of
convergence), so the decision was made to stop and accept the scale-400 checkpoint at 314/400
working rather than keep re-running the same subset indefinitely. These 23 are *not* known to be
permanently broken (they hit ordinary transient errors, not the Step-2a bug), just not pursued
further at this checkpoint — a future scale-up run may recover some of them incidentally.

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

## Scale 200 (attempted) — 167 working stories

*(source: Exp 11, Kaggle kernel v16, 5 seeds, same 203-example leakage-free test. Pipeline ledger
above reports 168 working from the raw Stage-1/2 output scan; the training data itself was built
from 167 — the same known first-N-by-list-position-vs-actual-extraction-order artifact noted there,
±1 story, not a new discrepancy.)*

| Source | Input | seeds | pr_auc | precision_pos | recall_pos | f1_pos | macro_f1 |
|---|---|---|---|---|---|---|---|
| Synthetic (V1) | Full context | 5 | 0.403 ± 0.015 | 0.384 ± 0.011 | 0.787 ± 0.066 | 0.515 ± 0.016 | 0.411 ± 0.044 |
| Synthetic (V1) | Question-only | 5 | 0.509 ± 0.019 | 0.497 ± 0.012 | 0.869 ± 0.031 | 0.632 ± 0.011 | **0.424 ± 0.039** |
| Real Abg-CoQA | Full context | 5 | 0.462 ± 0.034 | 0.457 ± 0.060 | 0.562 ± 0.323 | 0.445 ± 0.089 | 0.460 ± 0.113 |
| Real Abg-CoQA | Question-only | 5 | 0.513 ± 0.038 | 0.492 ± 0.005 | **0.976 ± 0.048** | **0.654 ± 0.016** | 0.342 ± 0.018 |

Baselines: majority 0.384 · position-probe 0.470.

**Note**: `real200_qonly` recall hit **1.000 in 4 of 5 seeds individually** (5th seed 0.880) — see
`RESULTS_EXP.md` Exp 11 for the full per-seed breakdown of every metric, not just this mean.

---

## Scale 250 (attempted) — 210 working stories

*(source: Exp 12, Kaggle kernel v17, 5 seeds, same 203-example leakage-free test — trained together
with scale 300 in one kernel run.)*

| Source | Input | seeds | pr_auc | precision_pos | recall_pos | f1_pos | macro_f1 |
|---|---|---|---|---|---|---|---|
| Synthetic (V1) | Full context | 5 | 0.419 ± 0.038 | 0.396 ± 0.013 | 0.769 ± 0.023 | 0.523 ± 0.011 | 0.450 ± 0.033 |
| Synthetic (V1) | Question-only | 5 | 0.538 ± 0.029 | 0.486 ± 0.004 | 0.861 ± 0.036 | 0.622 ± 0.011 | 0.401 ± 0.023 |
| Real Abg-CoQA | Full context | 5 | 0.439 ± 0.012 | 0.400 ± 0.027 | 0.772 ± 0.109 | 0.523 ± 0.024 | 0.435 ± 0.095 |
| Real Abg-CoQA | Question-only | 5 | 0.542 ± 0.016 | 0.498 ± 0.009 | **0.968 ± 0.033** | **0.658 ± 0.003** | 0.370 ± 0.049 |

Baselines: majority 0.384 · position-probe 0.470.

**Note**: `syn250_qonly` PR-AUC (0.538) is the highest synthetic q-only value seen up to this scale —
see `RESULTS_EXP.md` Exp 12 for the full per-seed breakdown and the emerging-trend discussion.

---

## Scale 300 (attempted) — 251 working stories

*(source: Exp 12, Kaggle kernel v17, 5 seeds, same 203-example leakage-free test — trained together
with scale 250 in one kernel run.)*

| Source | Input | seeds | pr_auc | precision_pos | recall_pos | f1_pos | macro_f1 |
|---|---|---|---|---|---|---|---|
| Synthetic (V1) | Full context | 5 | 0.424 ± 0.031 | 0.395 ± 0.007 | 0.785 ± 0.064 | 0.525 ± 0.011 | 0.439 ± 0.040 |
| Synthetic (V1) | Question-only | 5 | **0.558 ± 0.024** | 0.491 ± 0.005 | 0.835 ± 0.042 | 0.618 ± 0.009 | 0.425 ± 0.034 |
| Real Abg-CoQA | Full context | 5 | 0.427 ± 0.047 | 0.390 ± 0.014 | **0.936 ± 0.041** | 0.550 ± 0.012 | 0.342 ± 0.062 |
| Real Abg-CoQA | Question-only | 5 | 0.516 ± 0.013 | 0.491 ± 0.003 | 0.944 ± 0.055 | 0.645 ± 0.016 | 0.362 ± 0.029 |

Baselines: majority 0.384 · position-probe 0.470.

**Note**: `syn300_qonly` PR-AUC (0.558) is the highest value in the whole ledger, continuing the
200→250→300 upward run. `real300_full` recall (0.936) is a new high for full-context real, and its
macro-F1 (0.342) ties `real200_qonly` for the worst-balanced config seen so far — see `RESULTS_EXP.md`
Exp 12 for the full per-seed breakdown and discussion.

---

## Scale 350 (attempted) — 284 working stories

*(source: Exp 13, Kaggle kernel v18, 5 seeds, same 203-example leakage-free test — trained together
with scale 400 in one kernel run. 11 stories still open after 2 retry passes, not chased further —
see the pipeline-progress ledger above.)*

| Source | Input | seeds | pr_auc | precision_pos | recall_pos | f1_pos | macro_f1 |
|---|---|---|---|---|---|---|---|
| Synthetic (V1) | Full context | 5 | 0.413 ± 0.023 | 0.394 ± 0.004 | 0.769 ± 0.082 | 0.520 ± 0.020 | 0.443 ± 0.027 |
| Synthetic (V1) | Question-only | 5 | 0.520 ± 0.033 | 0.496 ± 0.014 | 0.824 ± 0.127 | 0.616 ± 0.050 | **0.441 ± 0.027** |
| Real Abg-CoQA | Full context | 5 | **0.474 ± 0.061** | 0.409 ± 0.022 | 0.785 ± 0.140 | 0.532 ± 0.021 | 0.444 ± 0.095 |
| Real Abg-CoQA | Question-only | 5 | 0.542 ± 0.031 | 0.488 ± 0.008 | 0.928 ± 0.050 | 0.639 ± 0.017 | 0.364 ± 0.027 |

Baselines: majority 0.384 · position-probe 0.470.

**Note**: `syn350_qonly` PR-AUC (0.520) drops back below `syn300`'s 0.558 — the 200→250→300 upward
run does not continue here, breaking Exp 12's "3 checkpoints monotonic" read (see "Reading the
curve" below). `real350_full` PR-AUC (0.474) is a new high for full-context real, clearing the
prior max (200's 0.462) — see `RESULTS_EXP.md` Exp 13 for the full per-seed breakdown.

---

## Scale 400 (attempted) — 314 working stories

*(source: Exp 13, Kaggle kernel v18, 5 seeds, same 203-example leakage-free test — trained together
with scale 350 in one kernel run. 23 stories still open after 2 retry passes, not chased further —
see the pipeline-progress ledger above.)*

| Source | Input | seeds | pr_auc | precision_pos | recall_pos | f1_pos | macro_f1 |
|---|---|---|---|---|---|---|---|
| Synthetic (V1) | Full context | 5 | 0.416 ± 0.017 | 0.385 ± 0.016 | 0.762 ± 0.063 | 0.510 ± 0.018 | 0.422 ± 0.050 |
| Synthetic (V1) | Question-only | 5 | 0.551 ± 0.023 | 0.492 ± 0.009 | 0.848 ± 0.029 | 0.622 ± 0.008 | 0.422 ± 0.035 |
| Real Abg-CoQA | Full context | 5 | **0.482 ± 0.032** | 0.399 ± 0.025 | 0.928 ± 0.085 | 0.555 ± 0.007 | 0.358 ± 0.098 |
| Real Abg-CoQA | Question-only | 5 | 0.498 ± 0.027 | 0.491 ± 0.004 | 0.965 ± 0.026 | 0.650 ± 0.006 | 0.346 ± 0.028 |

Baselines: majority 0.384 · position-probe 0.470.

**Note**: `syn400_qonly` PR-AUC (0.551) partially recovers from 350's dip but stays below 300's peak
(0.558) — two more points confirm no monotonic scaling trend through 7 checkpoints. `real400_full`
PR-AUC (0.482) is the highest value in the whole ledger for that cell, two checkpoints in a row
(350, 400) now above the old 200-era max — worth watching. `real400_qonly` macro-F1 (0.346) is
tied for the worst-balanced config seen so far, and `real400_full` recall (0.928, seeds up to
1.000) confirms real's full-context over-firing (first seen at 300) persists at scale — see
`RESULTS_EXP.md` Exp 13 for the full per-seed breakdown.

---

## Reading the curve (settled by Exp 14)

- **PR-AUC does not improve with scale, and that is now a measured result rather than an open
  question.** Question-only, 10 seeds, all scales in one run: synthetic slope +0.013 per 10× data
  (p=0.43), real −0.006 (p=0.69); synthetic spans 0.518–0.529 over 511→1915 training examples. Six
  experiments produced apparent trends here (Exp 8 up, 9/10 gone, 11 ruled out, 12 up over three
  checkpoints, 13 broken) — **all of it was 5-seed sampling noise.** Do not re-test this without
  either a far larger jump in scale or a larger test set.
- **The model does learn real signal; it just saturates immediately.** All 14 configs sit at
  0.515–0.542, comfortably above both the majority baseline (0.384) and the position-probe ceiling
  (0.470) — so this is not "the task is unlearnable", it is "the first ~500 synthetic examples
  extract essentially all of what this setup can extract."
- **Positive-F1 (question-only) is stable at ~0.62 synthetic / ~0.65 real** across all 7 scales —
  unchanged from the 5-seed runs, and still the reproducible, paper-comparable number.
- **Synthetic-vs-real balance is the real finding.** Synthetic wins macro-F1 at all 7 scales
  (p<0.01 at 6/7); real wins recall at all 7 (all significant) by over-firing "ambiguous" (up to
  0.983 recall at 0.349 macro-F1). Both rank about equally well by PR-AUC — the two sources differ
  in **calibration/balance, not ranking**. Earlier claims that this gap *widens with scale* are
  withdrawn: at 10 seeds it is large and flat, not growing.
- **Full-context remains unevaluated at 10 seeds** and was dropped from Exp 14 (never cleared the
  position-probe baseline in 7 checkpoints; ~55% of the wall clock). Its 5-seed numbers in the
  master table below should be read with the same skepticism the question-only 5-seed numbers just
  earned.
- **Where the binding constraint probably is now**: the test set is 203 examples / 78 positives. Its
  resolution — not the training-set size — may be what caps every number here. Worth quantifying
  before spending more GPU or pipeline time on training-side scale.

## Provenance
- Scale 100/150 rows: `results_exp/result_exp_10.json` (Exp 10, commit `b597a96`).
- Scale 200 row: `results_exp/result_exp_11.json` (Exp 11, kernel v16).
- Scale 250/300 rows: `results_exp/result_exp_12.json` (Exp 12, kernel v17).
- Scale 350/400 rows: `results_exp/result_exp_13.json` (Exp 13, kernel v18).
- **Question-only authoritative table: `results_exp/result_exp_14.json` (Exp 14, kernel
  `clarifigraph-ambiguity-qonly-10seed` v1 — all 7 scales x 10 seeds in one run).**
- Training data: `data_scaling/{syn,real}{100,150,200,250,300,350,400}_{train,val}.jsonl` (committed).
