# Task and metrics

What Phase 2 measures: the task, the inputs, the training sources, the metrics and the test sets.
How the data is built: `data_construction.md`. How the model is trained: `training_method.md`.
How to read the results: `results.md`.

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
| **Full context** | `[CTX] story` + the earlier question-answer pairs, up to 2 (`[USR] q` / `[ASST] a`) + `[USR] the judged question`, always last | 18, 20 |

"Full context" does not mean the whole conversation. Abg-CoQA keeps only the 1–2
question-answer pairs just before the judged question, and the earlier turns of the conversation
are not included. Our synthetic dialogues are built the same way: Stage 2 places up to two
question-answer pairs before the ambiguous question (`--prior-turns`, default 2; see the pipeline
doc `docs/dialogue_generation.md` at the repo root), and fewer when no suitable pair exists. In the
training pools, real dialogues have 1 earlier question (281 dialogues) or 2 (86); synthetic
dialogues have 2 (674 of 846), none (169) or 1 (3).

## Two training sources, matched

| Source | Where it comes from |
|---|---|
| **real** | Abg-CoQA training dialogues (`data/external/coqa_abg_train.json`) |
| **syn** (synthetic) | Our pipeline's final dialogues (`outputs/collapsed_datasets/`) for the same stories |

The two are **matched**: for every story, each source contributes exactly one dialogue per seed,
so both models learn from the same stories and the same number of dialogues. The comparison is
about *what is in* the dialogues, not how many there are.

## Dialogues available per scale

How many ambiguous dialogues each source has for the same stories:

| Stories attempted | Stories used | Abg-CoQA ambiguous dialogues | Synthetic dialogues | Synthetic ÷ Abg-CoQA |
|---|---|---|---|---|
| 100 | 82 | 90 | 229 | 2.5× |
| 200 | 167 | 189 | 451 | 2.4× |
| 300 | 250 | 290 | 681 | 2.3× |
| 400 | 312 | 367 | 846 | 2.3× |

Every synthetic dialogue is ambiguous: the pipeline only writes dialogues for ambiguous relations,
one for each it finds in the story's graph. Abg-CoQA also has non-ambiguous entries; only its
ambiguous ones are counted here, and it usually has one per story. Training still uses one dialogue per story from
each source, so both sides train on the same number of dialogues.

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
| **Position-only probe** | Logistic regression on nothing but the number of `[USR]` and `[ASST]` markers in the input: it sees how deep in the dialogue a turn is, not what it says. | Full context only (Exp 18, 20) |

**Why the position probe exists.** In the synthetic training data the ambiguous question almost
always comes at the same depth — right after two question-answer pairs — and every earlier turn is
not ambiguous. A full-context model can therefore score well by counting turns instead of reading
the question. The probe measures how far turn-counting alone gets; a model that does not beat it
has learned depth, not ambiguity. It is fitted on each run's own training data, with its threshold
tuned on that run's validation data, like the model. In question-only mode every input has exactly
one `[USR]` and no `[ASST]`, so the probe has nothing to use and is not run.

## The test sets

| Exp | Mode | Test stories | Examples | Positive |
|---|---|---|---|---|
| 16 | question only | pool A (82) | 356 | 75 |
| 17 | question only | pool A (82) | 522 | 75 |
| 18 | full context | pool A (82) | 645 | 78 |
| 19 | question only | all 500 (495 with rows) | 2095 | 100 |
| 20 | full context | all 500 (495 with rows) | 2674 | 105 |

Pool A is the 82 test stories that contain an ambiguous turn and whose ambiguity is not about
time; "all" is every story in the Abg-CoQA test file.

Why the pool-A test changes size while the stories stay the same:
- **356 → 522 (Exp 16 → 17):** Exp 17 adds the user's replies to clarification questions, all
  labelled 0. Positives stay at 75; only the negatives grow.
- **522 → 645 (Exp 17 → 18):** without the dialogue history, the same question often appears in
  several Abg-CoQA entries and has to be merged into one example (136 rows merged). With the history
  in the input those rows differ and stay separate (13 merged), and positives rise from 75 to 78.

The full construction, with every count: `data_construction.md`, "Test data".
