# Results (Exp 16–20)

What the matched real-vs-synthetic experiments found. Terms and metrics: `task_and_metrics.md`.
Every number here is a mean over 5 seeds, taken from `experiment_ledger.md`; that file has the ±
standard deviations, all five metrics, every per-seed value (in each experiment's toggle) and the
reasoning at the time.

## How to read the numbers

- **Each number is a mean over 5 seeds.** The ledger gives the ± standard deviation; if two
  configurations' ± ranges overlap, the difference may be training noise (GPU non-determinism,
  which dialogue was sampled).
- **Synthetic vs real is tested per scale** with a paired t-test over the 5 shared seeds; scales
  with p < 0.05 are marked ✱.
- **Compare PR-AUC with its test's floor**, the test set's positive rate (the "Floor" row of each table).
  Each test has its own floor, so absolute PR-AUC does not compare across test sets — compare a
  model with its own test's floor, and synthetic with real on the same test.
- **Seed spread differs by source.** Most stories have only one Abg-CoQA dialogue, so for real
  data the seed mostly changes the model's initialisation; synthetic stories have several
  dialogues (`task_and_metrics.md`, "Dialogues available per scale"), so the seed also changes the
  training data.

## In short

1. **Question only: synthetic beats real.** Trained on our dialogues, the model ranks real
   ambiguous turns better than when trained on the same number of real Abg-CoQA dialogues — on
   both test sets (Exp 17: 6 of 7 scales; Exp 19: 7 of 7).
2. **Full context: nothing works, and real edges ahead.** With the earlier turns in the input, no
   model clearly beats a probe that only counts turns, and synthetic now loses to real (Exp 18:
   wins 2 of 7; Exp 20: 1 of 7). The likely cause is a turn-depth shortcut that points the wrong
   way in synthetic data.
3. **Both patterns replicate** on two independently built test sets (pool A and all stories).
4. **All models are weak on thresholded metrics.** Almost none beats "always say not ambiguous" on
   macro-F1. With 165–720 training rows per model, the usable signal is in the ranking (PR-AUC),
   not in a fixed decision.

## Question only (Exp 17, Exp 19)

PR-AUC, real vs synthetic, per scale. ✱ = synthetic and real differ at p < 0.05 (paired over the 5
seeds).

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

**What it means.**
- **Exp 17 (pool A):** from scale 250 on, synthetic reaches 1.44–1.48× the floor while real stays
  at 1.04–1.13×. Synthetic also wins recall and positive-class F1 at all 7 scales.
- **Exp 19 (all 500 test stories):** synthetic wins every scale; `syn400` reaches 1.72× the floor.
  Real trained at scales 100, 150, 250 and 300 sits at or below the floor — no better than chance
  ranking — while every synthetic model clears it.
- **Where the difference comes from.** Re-scoring Exp 17's saved predictions on Exp 16's smaller
  test (the same stories without the reply-to-clarification rows) shrinks the gap to almost
  nothing (mean change −0.006). So the gap comes from the **user replies to clarifications**, which
  are all labelled 0: adding them lowers the real-trained model's PR-AUC more, meaning it ranks
  more of those replies ("No, how was his body hurt?", "Yes.") as ambiguous than the
  synthetic-trained model does. Which replies, exactly, has not been analysed yet.
- **Stability.** Real's thresholded results swing widely between seeds (Exp 17 `real250` recall
  0.47 ± 0.37, single seeds from 0.11 to 0.99); synthetic's spread is about a third of that from
  scale 300 on. Real training data does not settle on a stable operating point at this size.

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

✱ here = synthetic significantly **worse** than real.

**What it means.**
- **Turn counting wins.** In Exp 18, **0 of 14** models beat the position probe; the best,
  `real300` at 0.143, is still below its 0.150. The probe is even a cautious bar: knowing only the
  turn depth and that depth's positive rate in the test reaches 0.278. In Exp 20, only `real350`
  and `real400` pass the probe, by about 3%. Full context, as built here, teaches the model to count
  turns rather than to read the question.
- **Synthetic flips from best to worst.** The training rows are the *same* as in Exp 17 / 19 — only
  the input string differs — so the reversal comes from what the model can see. The leading
  explanation (not yet tested directly): in synthetic dialogues the ambiguous question is always
  the 3rd user turn (678 of 678 turn-3 questions are positive), while in real Abg-CoQA deeper turns
  are *less* often ambiguous (49% with one earlier turn, 28% with two). A model that learns
  "deeper = ambiguous" from synthetic data is wrong on real data. Details:
  `fullctx_challenges.md`.
- **Real's lead is partly over-firing.** In Exp 18, real models reach recall 0.92–0.96 with
  precision stuck near 0.17 — they call most turns ambiguous. In Exp 20 real is ahead on precision
  too, so its edge there looks genuine, though small at these absolute values.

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

- **Absolute PR-AUC does not compare across tests.** Each test has its own floor (0.144, 0.121,
  0.048, 0.039); compare within a test only.
- **Which matching is fair is open.** Exp 15 matched synthetic to real by number of *examples* and
  real won on PR-AUC; Exp 16–20 match by number of *dialogues* and synthetic wins (question only).
  Both are defensible; they answer different questions — "are our dialogues better?" vs "is our
  data, as produced, better?".
- **No clear scaling trend.** Real is flat across a 3.8× increase in stories. Synthetic's jump at
  scale 250 in Exp 17 does not repeat in Exp 19 (where it climbs gradually), so it is not a general
  property.
- **Known test label noise.** About 1% of question-only test rows are clarification replies that
  are themselves ambiguous but labelled 0 (`data_construction.md`). This penalises a model that
  flags them; the expected PR-AUC cost (−0.016 to −0.030) is smaller than the main gaps.
- **Exp 16** (the first matched run) is not in the tables above: its validation set did not match
  its test (`data_construction.md`), making four of its five metrics uninformative. On PR-AUC,
  the one usable metric, synthetic won 6 of 7 scales.

## Earlier findings that still hold

From Exp 1–15 (`../exp1-15/` and `experiment_ledger.md`), confirmed or sharpened by Exp 16–20:

- **Question only beats full context** on real data — first seen in Exp 2, confirmed in Exp 6–7
  and now at scale in Exp 18 / 20.
- **Performance is flat over this data range.** Exp 14 (10 seeds, all 7 scales in one run) found
  no scaling slope (p = 0.43); earlier apparent trends were seed noise.

The ledger's "Cross-experiment synthesis" section tracks how each claim changed over the 20
experiments.
