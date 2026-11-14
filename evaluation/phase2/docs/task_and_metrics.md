# Task and metrics

What Phase 2 measures and how to read its numbers. How the data is built: `data_construction.md`.
How the model is trained: `training_method.md`.

## The question

Does training on our generated dialogues help a model detect ambiguity in **real** conversations?
To answer it, the same classifier is trained twice on the same stories — once on our synthetic
dialogues, once on the real human-annotated Abg-CoQA dialogues — and both are tested on real
Abg-CoQA dialogues neither has seen.

## The task

Binary classification of **one user turn**: is this question ambiguous, i.e. should an assistant
ask a clarification question before answering?

| Label | Which turns |
|---|---|
| **1** (ambiguous) | The target question of an Abg-CoQA entry marked `ambiguous`; in synthetic data, the ambiguous opening question of a dialogue. |
| **0** (not ambiguous) | Every other user turn: earlier questions in the dialogue, the user's reply to a clarification question (`clr_ans`, test and validation only), and the target question of a `non_ambiguous` entry (test and validation only). |

The model is ModernBERT-base with a two-class head (`training_method.md`).

## Two input modes

The same turn can be shown to the model in two ways:

| Mode | The model reads | Experiments |
|---|---|---|
| **Question only** | `[CTX] story` + `[USR] the judged question` | 16, 17, 19 |
| **Full context** | `[CTX] story` + every earlier turn (`[USR] q` / `[ASST] a`) + `[USR] the judged question`, always last | 18, 20 |

"Full context" is short: Abg-CoQA keeps only 1–2 earlier question-answer pairs per entry, not the
whole conversation. Our synthetic dialogues follow the same construction: Stage 2 places up to two
question-answer pairs before the ambiguous question (`--prior-turns`, default 2; see the
pipeline doc `docs/dialogue_generation.md` at the repo root), and fewer when no suitable earlier pair exists. In the training
pools, real dialogues have 1 earlier question (281 dialogues) or 2 (86); synthetic dialogues have
2 (674 of 846), none (169) or 1 (3).

## Two training sources, matched

| Source | Where it comes from |
|---|---|
| **real** | Abg-CoQA training dialogues (`data/external/coqa_abg_train.json`) |
| **syn** (synthetic) | Our pipeline's final dialogues (`outputs/collapsed_datasets/`) for the same stories |

The two are **matched**: for every story, each source contributes exactly one dialogue per seed,
so both models learn from the same stories and the same number of dialogues. The comparison is
about *what is in* the dialogues, not how many there are.

## Training volume per story

How much each source offers for one story, over the 312 stories used (counts from the training
pools, question-only rows):

| | Real (Abg-CoQA) | Synthetic (ours) |
|---|---|---|
| Candidate dialogues per story | 1.18 on average — 263 stories have just one | 2.71 on average — up to 13 |
| Training rows per dialogue | 2.23 (1–2 earlier questions + the ambiguous one) | 2.60 (mostly 2 earlier questions + the ambiguous one) |
| Training rows per story, all candidates | 2.63 | 7.04 |
| **Training rows per story, one dialogue (what is used)** | **2.23** | **2.56** |

Synthetic data offers about 2.7× as many rows per story, because the pipeline produces one dialogue
for every ambiguous relation it finds, while Abg-CoQA usually has one ambiguous entry per story.
Matching on one dialogue per story uses only part of that and narrows the gap to about 15%: at
scale 400, ~693 real against ~794 synthetic training rows per seed. Exp 8–15 did not match this
way and trained synthetic models on about 3.3× more examples than real ones
(`experiment_ledger.md`, "Cross-experiment synthesis").

## The grid

Each experiment trains **7 scales × 5 seeds × 2 sources = 70 models**.

- **Scale** = how many curated stories are made available: the first 100, 150, … 400 ids of
  `data/dataset-prep/non-temporal_curation/kept_ids.txt`. Not every story has both a real and a
  synthetic dialogue, so the working story count is 82, 126, 167, 209, 250, 282, 312.
- **Seed** = 42–46. The seed picks which dialogue each story contributes, which stories go to
  validation, and the model's initialisation.

## Metrics

All metrics are computed on the test set, for the positive (ambiguous) class unless stated.

| Metric | What it measures | How to read it |
|---|---|---|
| **PR-AUC** (headline) | Area under the precision-recall curve (average precision): how well the model *ranks* ambiguous turns above the rest. No threshold involved. | Compare it to the **floor**, the test set's positive rate: a model that ranks at random, or always predicts one class, scores the floor. "1.5× the floor" is a real gain; at the floor, the model learned nothing usable. |
| **Precision, recall, F1** | Positive-class scores after turning probabilities into yes/no at a threshold. | The threshold is tuned on validation (best positive-class F1) and then frozen — never chosen from the test set. |
| **Macro-F1** | The average of the F1 for each class. | Rewards a model that is right on *both* classes. Under heavy imbalance it is hard to beat: always answering "not ambiguous" already scores 0.44–0.49 on these tests. |

## Baselines

| Baseline | What it is | Used in |
|---|---|---|
| **Majority class** | Always predict 0 (the training sets are 38–45% positive, so 0 is always the majority). PR-AUC = the floor, positive-class F1 = 0, macro-F1 high. | All experiments |
| **Position-only probe** | Logistic regression on nothing but the number of `[USR]` and `[ASST]` markers in the input — it sees how deep in the dialogue a turn is, not what it says. Fitted on each run's own training data, threshold tuned on its validation data, same as the model. | Full context only (Exp 18, 20). In question-only every input has exactly one `[USR]` and no `[ASST]`, so the probe has nothing to use. |

**If a full-context model does not beat the position probe, it has learned to count turns, not to
detect ambiguity.**

## The test sets

| Exp | Mode | Test stories | Examples | Positive | Floor |
|---|---|---|---|---|---|
| 16 | question only | pool A (82) | 356 | 75 | 0.211 |
| 17 | question only | pool A (82) | 522 | 75 | 0.144 |
| 18 | full context | pool A (82) | 645 | 78 | 0.121 |
| 19 | question only | all 500 (495 with rows) | 2095 | 100 | 0.048 |
| 20 | full context | all 500 (495 with rows) | 2674 | 105 | 0.039 |

Pool A is the 82 test stories that contain an ambiguous turn and whose ambiguity is not about
time; "all" is every story in the Abg-CoQA test file.

Why the pool-A test changes size while the stories stay the same:
- **356 → 522 (Exp 16 → 17):** Exp 17 adds the user's replies to clarification questions, all
  labelled 0. Positives stay at 75; only the negatives grow.
- **522 → 645 (Exp 17 → 18):** without the dialogue history, the same question often appears in
  several Abg-CoQA entries and has to be merged into one example (136 rows merged). With the history
  in the input those rows differ and stay separate (13 merged), and positives rise from 75 to 78.

The full construction, with every count: `data_construction.md`, "Test data".

## Reading the numbers

- **Every number is a mean ± standard deviation over 5 seeds.** If two configurations' ± ranges
  overlap, the difference may be training noise (GPU non-determinism, which dialogue was sampled).
- **Synthetic vs real is tested per scale** with a paired t-test over the 5 shared seeds; scales
  with p < 0.05 are marked ✱ in `results.md` and the ledger.
- **Absolute PR-AUC does not compare across test sets.** Each test has its own floor (0.211 down
  to 0.039). Compare a model with its own test's floor, and synthetic with real on the same test.
- **Seed spread differs by source.** Real has 1.18 candidate dialogues per story on average, so
  most stories always contribute the same one and the seed mostly changes the model's
  initialisation. Synthetic has 2.71, so the seed also changes the training data.
