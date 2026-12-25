# Results (Exp 16–20)

What the matched real-vs-synthetic experiments found. Terms and metrics: `task_and_metrics.md`.
Every number here is a mean over 5 seeds, taken from `experiment_ledger.md`; that file has the ±
standard deviations, all five metrics, every per-seed value (in each experiment's toggle) and the
reasoning at the time.

## How to read the numbers

- **Scale** = stories attempted: the first 100, 150, … 400 curated stories, of which 82–312 are
  used (`task_and_metrics.md`, "The grid").
- **Each number is a mean over 5 seeds** (42–46). The ledger gives the ± standard deviation; if
  two configurations' ± ranges overlap, the difference may be training noise (GPU
  non-determinism, which dialogue was sampled).
- **Compare PR-AUC with its test's floor**, the test set's positive rate (the "Floor" row of each
  table). Each test has its own floor, so absolute PR-AUC does not compare across test sets —
  compare a model with its own test's floor, and synthetic with real on the same test.
- **"Synthetic wins"** counts the scales where synthetic's mean PR-AUC is higher than real's. A
  win is not necessarily significant; the ✱ marks show which differences are.
- **Seed spread differs by source.** Most stories have only one Abg-CoQA ambiguous dialogue, so for
  real data the seed mostly changes the model's initialisation; synthetic stories have several
  dialogues (`task_and_metrics.md`, "Dialogues available per scale"), so the seed also changes
  the training data.

### The significance test (✱)

At each scale we ask: is synthetic's PR-AUC different from real's by more than seed noise?

1. **Pair by seed.** For a given seed, the real model and the synthetic model share the same
   validation stories, the same seed for sampling and initialisation, and the same test set. So
   each seed gives one pair of PR-AUC values, and their difference (synthetic − real) cancels
   what the two have in common.
2. **Five differences, one per seed.** Example, Exp 17, scale 300:

   | Seed | 42 | 43 | 44 | 45 | 46 |
   |---|---|---|---|---|---|
   | real | 0.149 | 0.144 | 0.165 | 0.160 | 0.173 |
   | syn | 0.218 | 0.222 | 0.191 | 0.233 | 0.173 |
   | syn − real | +0.069 | +0.078 | +0.027 | +0.073 | +0.000 |

3. **Paired t-test, two-sided, on the five differences** (4 degrees of freedom). It asks whether
   their mean (+0.049 here) is far enough from 0, given how much the five vary, to be unlikely if
   there were no real difference. Here t = 3.21, p = 0.033.
4. **✱ = p < 0.05.** The test is two-sided, so ✱ marks a significant difference in either
   direction; the numbers show which source is ahead.

Every p-value in the ledger reproduces from its per-seed values this way. The limits of this test
are under "Caveats".

## In short

1. **Question only: synthetic beats real.** Trained on our dialogues, the model ranks real
   ambiguous turns better than when trained on the same number of real Abg-CoQA dialogues — on
   both test sets (Exp 17: 6 of 7 scales; Exp 19: 7 of 7).
2. **Full context: no model does better than counting turns, and real edges ahead.** With the
   earlier question-answer pairs in the input, no model clearly beats a probe that sees only how
   deep in the dialogue a turn is, and synthetic now loses to real (Exp 18: wins 2 of 7; Exp 20:
   1 of 7). Why synthetic flips is not yet tested; the leading explanation is below.
3. **Both patterns replicate** on two independently built test sets (pool A and all stories).
4. **All models are weak on thresholded metrics.** Almost none beats "always say not ambiguous" on
   macro-F1. With 164–731 training rows per model, the usable signal is in the ranking (PR-AUC),
   not in a fixed decision.

## Question only (Exp 17, Exp 19)

PR-AUC, real vs synthetic, per scale.

| Scale | Exp 17 real | Exp 17 syn | Exp 19 real | Exp 19 syn |
|---|---|---|---|---|
| 100 | 0.153 | 0.151 | 0.046 | 0.054 |
| 150 | 0.153 | 0.154 | 0.047 | 0.054 |
| 200 | 0.162 | 0.172 | 0.055 | 0.059 |
| 250 | 0.156 | 0.210 | 0.047 | 0.069 |
| 300 | 0.158 | **0.207** ✱ | 0.047 | 0.063 |
| 350 | 0.150 | 0.212 | 0.056 | 0.063 |
| 400 | 0.160 | **0.213** ✱ | 0.056 | **0.082** ✱ |
| **Floor** (test positive rate) | 0.144 | | 0.048 | |
| **Synthetic wins** | | 6 / 7 | | 7 / 7 |

✱ here: synthetic significantly better (Exp 17: p = 0.033, 0.042; Exp 19: p < 0.001).

**What it means.**
- **Exp 17 (pool A):** from scale 250 on, synthetic reaches 1.44–1.48× the floor while real stays
  at 1.04–1.11× (and never above 1.13× at any scale). Synthetic also wins recall and
  positive-class F1 at all 7 scales.
- **Exp 19 (all 500 test stories):** synthetic wins every scale; `syn400` reaches 1.72× the floor.
  Real trained at scales 100, 150, 250 and 300 sits just below the floor — no better than chance
  ranking — while every synthetic model clears it.
- **Where the difference comes from.** Exp 16's test is Exp 17's test without the replies to
  clarification questions. Re-scoring Exp 17's saved predictions on Exp 16's test shrinks the gap
  to almost nothing (mean change −0.006 over the 14 configurations). So the gap comes from the
  **replies**, which are all labelled 0: adding them lowers the real-trained model's PR-AUC more,
  which means it ranks more of those replies above the truly ambiguous questions than the
  synthetic-trained model does. Which replies, exactly, has not been analysed yet.
- **Stability.** Real's thresholded results swing widely between seeds: Exp 17 `real250` recall is
  0.47 ± 0.37, with single seeds from 0.01 to 1.00. Synthetic's spread is about a third of real's
  from scale 300 on (`syn300` recall 0.74 ± 0.08 vs `real300` 0.62 ± 0.35). Real training data
  does not settle on a stable operating point at this size.

## Full context (Exp 18, Exp 20)

| Scale | Exp 18 real | Exp 18 syn | Exp 20 real | Exp 20 syn |
|---|---|---|---|---|
| 100 | 0.124 | 0.133 | 0.056 | 0.057 |
| 150 | 0.123 | 0.125 | 0.055 | 0.053 |
| 200 | 0.123 | 0.108 | 0.056 | **0.043** ✱ |
| 250 | 0.120 | 0.117 | 0.056 | 0.054 |
| 300 | 0.143 | **0.101** ✱ | 0.057 | 0.050 |
| 350 | 0.132 | 0.108 | 0.060 | **0.041** ✱ |
| 400 | 0.121 | 0.100 | 0.060 | **0.045** ✱ |
| **Floor** | 0.121 | | 0.039 | |
| **Position-only probe** | 0.150 | 0.150 | 0.058 | 0.058 |
| **Synthetic wins** | | 2 / 7 | | 1 / 7 |

✱ here: synthetic significantly **worse** (Exp 18: p = 0.012; Exp 20: p = 0.013, 0.023, 0.003).
Synthetic's one Exp 20 win is a tie (+0.001 at scale 100).

**Why the probe has one value per column.** It is refitted for every run, but the test set has
only 4 distinct turn depths, and every fit — real or synthetic, any scale or seed — ranks those 4
depths in the same order. PR-AUC depends only on that order, so it comes out the same every time
(verified in the ledger, Exp 18).

**What it means.** Two things need to be kept apart: what was measured, and the explanation.

- **Measured: no model does better than counting turns.** In Exp 18, **0 of 14** models beat the
  position probe; the best, `real300` at 0.143, is still below its 0.150. In Exp 20, only
  `real350` and `real400` pass the probe, by about 3%. So whatever the full-context models learn,
  it adds nothing over knowing the turn depth on these tests. The probe is also a cautious bar: a
  linear model on turn counts cannot fully use the test's depth pattern, and an oracle that ranks
  each depth by that depth's positive rate *in the test* reaches 0.278. That oracle cheats (it
  uses the test labels), but it shows how much depth alone can explain.
- **Explanation, not yet tested: synthetic data teaches "deeper = ambiguous", and real data says
  the opposite.** The training rows are the *same* as in Exp 17 / 19 — only the input string
  differs — so the reversal comes from what the model can see. In the synthetic training pool,
  every 3rd user turn is the ambiguous question (674 of 674). In Abg-CoQA, deeper turns are
  *less* often ambiguous: the target question is ambiguous in 49% of training entries with one
  earlier pair and 28% with two (pool-A test: 50% and 22%). A model that learns depth from
  synthetic data is therefore wrong on real data. We have not checked directly that the models
  rely on depth (for example by scoring them on test turns of a single depth). Details:
  `fullctx_challenges.md`.
- **Real's lead is partly over-firing.** In Exp 18, real models at scales 250–400 reach recall
  0.92–0.96 with precision stuck near 0.17 — they call most turns ambiguous. In Exp 20 real is
  ahead on precision too (at all 7 scales), so its edge there looks genuine, though small at these
  absolute values.

So it is fair to say: *full context, as built here, does no better than counting turns, and the
most likely reason synthetic loses is a turn-depth pattern in its data.* It is not yet fair to
say the models *learned* to count turns.

## Thresholded metrics

| Exp | Majority baseline macro-F1 | Models above it |
|---|---|---|
| 17 | 0.461 | 1 of 14 (`real150`, 0.488) |
| 18 | 0.468 | 0 of 14 |
| 19 | 0.488 | 0 of 14 |
| 20 | 0.490 | 0 of 14 |

Under heavy imbalance (4–14% positive), always predicting "not ambiguous" scores high on macro-F1,
and these small models don't beat it. This is why PR-AUC is the headline metric.

## Caveats

Each caveat says what the limit is, why it exists, and why it was not avoided.

- **PR-AUC values from different tests cannot be compared.**
  *Why:* a model that ranks at random scores the test's positive rate, and that rate differs per
  test (0.144, 0.121, 0.048, 0.039). So 0.213 on Exp 17 and 0.082 on Exp 19 are not "better" and
  "worse": relative to their floors they are 1.48× and 1.72×.
  *Why not avoided:* the two test sets answer different questions (the 82 stories of pool A vs all
  500), so their positive rates differ by construction. We compare within one test, or as a
  multiple of its floor.

- **Only 5 seeds, so the significance test is weak.**
  *Why:* a t-test on 5 pairs needs a large, consistent difference to reach p < 0.05. Some
  differences that look clear are not significant (Exp 17, scale 250: +0.054, p = 0.057). A scale
  without ✱ means "not shown", not "no difference".
  *Why not avoided:* one experiment (70 models) takes 2.4–3.4 GPU-hours on Kaggle, which allows
  ~30 GPU-hours a week; more seeds multiply that. The saved per-example test predictions allow a
  stronger, example-level paired test without retraining; it has not been run yet.

- **The ✱ marks are not corrected for running many tests.**
  *Why:* 28 tests were run (7 scales × 4 experiments). At p < 0.05, about 1 of them could come out
  significant by chance alone even with no real differences. So a single ✱ on its own means
  little; what carries weight is the pattern (synthetic ahead at 6–7 of 7 scales in question only,
  behind at most scales in full context, on two test sets).
  *Why not avoided:* a correction (for example Bonferroni, p < 0.05 / 28) would leave only Exp 19
  scale 400 (p < 0.001) and say nothing about the pattern. We report the uncorrected p and rely on
  the replication across test sets.

- **Stories and dialogues are matched, not total row counts.**
  *Why:* the two sources differ in both dialogues per story and turns per dialogue. Across the 312
  matched stories, the candidate training pools hold 846 synthetic versus 367 real dialogues
  (2.3×), or 2,197 synthetic versus 820 real rows (2.68×). Sampling one dialogue per story per seed
  gives both sources the exact same 281 training stories and 281 ambiguous questions at scale 400,
  while synthetic averages 720 rows against 624 real rows (1.15×, or ~15% more rows overall — 96
  extra unambiguous prior-turn rows).
  *Why not avoided:* dialogues have different lengths, so both dialogue count and row count cannot
  be equal at once. Our result therefore compares dialogues as produced per story rather than
  equalised row counts. (An earlier row-matched check in Exp 15 used the deprecated Gen-2 builder
  and an older test set, and its PR-AUC drop was traced to a round-robin subsampling artefact
  rather than data volume; see `experiment_ledger.md`.)

- **No conclusion about scaling.**
  *Why:* real is flat across a 3.8× increase in stories (82 → 312). Synthetic's jump at scale 250
  in Exp 17 does not repeat in Exp 19 (where it climbs gradually to scale 400), so it is not a
  general property. With 5 seeds, a trend this small cannot be told apart from noise.
  *Why not avoided:* synthetic dialogues exist only for the first 400 curated stories (312 used),
  because of API cost. Whether more data helps needs more generated stories.

- **Some test labels are probably wrong.**
  *Why:* replies to clarification questions are labelled 0 by assumption. About 1% of
  question-only test rows are replies that are themselves underspecified ("Yes, where?", "Which
  insect?") and arguably ambiguous (`data_construction.md`). A model that flags them is penalised.
  The expected PR-AUC cost (−0.016 to −0.030) is smaller than the main gaps.
  *Why not avoided:* relabelling them would put our own judgement of ambiguity into the test, and
  that judgement is exactly what the models are being tested on.

- **Exp 16 is not in the tables.**
  *Why:* its validation set did not look like its test (39–45% positive vs 21%;
  `data_construction.md`, "Validation data"), so the tuned threshold fired on almost everything
  and four of its five metrics are uninformative. On PR-AUC, the one usable metric, synthetic won
  6 of 7 scales.
  *Why not avoided:* this was found after the run; Exp 17 fixed the validation set and replaces it.

## Earlier findings that still hold

From Exp 1–15 (`../exp1-15/` and `experiment_ledger.md`), confirmed or sharpened by Exp 16–20:

- **Question only beats full context** on real data — first seen in Exp 2, confirmed in Exp 6–7
  and now at scale in Exp 18 / 20.
- **Performance is flat over this data range.** Exp 14 (10 seeds, all 7 scales in one run) found
  no scaling slope (p = 0.43); earlier apparent trends were seed noise.

The ledger's "Cross-experiment synthesis" section tracks how each claim changed over the 20
experiments.