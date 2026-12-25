# Matched real-vs-synthetic setup — design decisions

> **Design record (Exp 16, revised for Exp 17).** The decisions behind the matched setup and the
> measurements that drove them. How the data is built today: `data_construction.md`. How the model
> is trained: `training_method.md`. Results: `results.md` and `experiment_ledger.md`.

## Why a matched setup

Exp 8–15 (the deprecated `convert_data.py` setup) trained on all dialogues per story, where
real-side deduplication collapse left synthetic with about 3.3× more question-only rows at scale
400 (1,915 vs. 575). Exp 15 tried to remove that gap by round-robin subsampling synthetic down to
real's example count, but its PR-AUC drop was later traced to a subsampling artefact rather than
data volume (575 matched synthetic rows scored 0.413 vs. 0.522 for 511 full synthetic rows in
Exp 14 on the same test; see `experiment_ledger.md`). The rebuilt matched setup (Exp 16–20) asks a
cleaner question — what each source gives when both contribute the **same number of dialogues** —
by drawing exactly one dialogue per story per source per seed.

Exp 16–20 were built from scratch. The earlier builders all depended on `convert_data.py`, whose
prior-turn jitter and hard-negative replies are full-context devices that were not to be carried
into this line of work.

## Decisions

| # | Decision | Choice and reason |
|---|---|---|
| 1 | Test pool | **Pool A**, the 82 non-temporal test stories with an ambiguous turn (see "Test pool A vs all stories"). Exp 19–20 later added the all-stories test. |
| 2 | Input mode | **Question only** for Exp 16–17. Full context came later (Exp 18, `fullctx_challenges.md`). |
| 3 | Test labels | One example per (story, question text), label = **Max** (see "Label conflicts"). |
| 4 | Training labels | Per sampled dialogue: earlier questions → 0, ambiguous question → 1. The 5 `DUP_SKIP` entries are dropped. |
| 5 | Quality filter | On test (and later validation) only, as in Exp 8–15. The real training side is not filtered. |
| 6 | Validation split | A **new 10% of P's stories per seed**, shared by both sources. A single fixed split was rejected: validation is small (19–68 rows in Exp 16), so one bad draw would be locked in; re-drawing per seed averages it out. |
| 7 | Which dialogue to sample | Uniform, by a seeded hash of (seed, dialogue id). No candidate needs preferring, since sampling one dialogue creates no label conflict (see below). |
| 8 | Scale axis | The first N ids of `kept_ids.txt`, as in Exp 10–15, so the scale axis stays continuous with the earlier curve. |

## Test pool A vs all stories

Only test stories that contain an ambiguous turn were marked temporal or not (82 `no`, 25 `yes`).
The other 393 test stories have no ambiguous turn, so adding them adds only negatives:

| Test | Stories | Examples (question only) | Positive |
|---|---|---|---|
| Pool A (Exp 17) | 82 | 522 | 75 (14.4%) |
| All stories (Exp 19) | 500 (495 with rows) | 2,095 | 100 (4.8%) |

Precision, F1 and PR-AUC all depend on how common the positive class is, so the same model scores
very differently on the two. Pool A was chosen first; Exp 19–20 then ran the all-stories test to
check that the findings hold there too. They do (`results.md`).

## Label conflicts: why the test needs a rule and training does not

Abg-CoQA entries are not separate dialogues. Each story has one CoQA conversation, and each entry
is a slice of it: one target question with 1 or 2 earlier pairs. Two entries of one story:

```
entry …|8|1   1 earlier pair   → ambiguous
      earlier  t7  Q: Is Whitetail young or old?                  A: old
      target   t8  Q: How is the breeze personified?

entry …|8|2   2 earlier pairs  → non_ambiguous
      earlier  t6  Q: Who else does he have to be careful around? A: Reddy Fox and others
      earlier  t7  Q: Is Whitetail young or old?                  A: old
      target   t8  Q: How is the breeze personified?
```

The same question gets opposite labels: with one earlier pair it is open, with two it is resolved.
Both annotations are correct. In question only the input is `[CTX] story [USR] question` either
way, so the earlier pairs that decide the label are not in the input.

**Test — every entry is used, so a rule is needed.** Over the 488 raw rows of the Exp 16 test (203
entries, before replies were added):

| Cause | What it is | Groups | Rows |
|---|---|---|---|
| A | an ambiguous target also appears as an earlier question (label 0) in another entry | 3 | 6 |
| B | the same target, `ambiguous` in one entry and `non_ambiguous` in another | 26 | 58 |
| C | two different turns with identical question text | 1 | 3 |
| **Total with opposite labels** | | **30** | **67 (13.7%)** |

Ways to resolve them, and what each does to the test:

| Option | Examples | Positive | Positive rate |
|---|---|---|---|
| raw, unresolved | 488 | 78 | 16.0% |
| **Max on (story, question text) — chosen** | **356** | **75** | **21.1%** |
| Max on (story, turn) | 360 | 75 | 20.8% |
| longest history wins | 360 | 57 | 15.8% |
| drop the 26 contested turns | 334 | 49 | 14.7% |

Max was chosen because dropping or overriding contested turns changes the class balance most. Why
Max is the right label in question only: `data_construction.md`, "Test data". Cause C cannot be
fixed by any rule, since question only has no turn position; it is one case.

**Training — one dialogue is sampled, so no rule is needed.** Only `ambiguous` entries are
candidates, and only one is sampled per story. In the example above, `…|8|2` is `non_ambiguous` and
never sampled, so turn 8 appears once, labelled 1. Causes A, B and C cannot occur. The one conflict
that can occur is inside a single dialogue: a target question that repeats one of its own earlier
questions ("Another?", "for what?"). Those 5 entries are dropped (`DUP_SKIP`).

## Matching is by dialogue, not by row

Across the 312 matched stories, the rebuilt Gen-3 candidate training pools hold 2,197 synthetic
versus 820 real rows (2.68×, reflecting ClarifiGraph's 2.70 records per story). Sampling one
dialogue per story per seed narrows this substantially: both sources share the exact same 281
training stories and 281 ambiguous questions, while a dialogue gives one row per user turn and the
two sources differ in length. At scale 400 a training set averages 624 real rows (622–629 per
seed) and 720 synthetic rows (709–731 per seed) — 1.15×, or about 15% more rows overall (96 extra
unambiguous prior-turn rows). This is far smaller than the deprecated 3.3× gap of Exp 8–15 and is
reported as a caveat (`results.md`) rather than corrected.

## Exp 16 outcome

The run worked as specified, but four of the five metrics were uninformative. Validation came from
the sampled training dialogues, so it was 39–45% positive against a 21.1% positive test. The
threshold tuned on it fired on almost everything: precision sat at the test's positive rate
(0.208–0.226) in all 14 configurations, and every model lost to the majority baseline on
macro-F1. PR-AUC, which uses no threshold, was unaffected; on it synthetic won 6 of 7 scales.

Setting the threshold from the test's positive rate would have fixed the symptom but is test
leakage, so it was not done. The real defect was that validation and test were built by different
recipes. Exp 17 fixed validation.

# Revision for Exp 17

Three changes. Training data is unchanged.

## 1. The test takes every user turn

`coqa_abg_test.json` has four fields that hold user turns:

| Field | Exp 16 | Exp 17 |
|---|---|---|
| `history_turns[].question` (earlier questions) | in | in |
| `target_turn.question` | in | in |
| `clarification_turn.answers[].clr_ans` (replies) | out | **in**, label 0 |
| `clarification_turn_2.answers[].clr_ans` | out | out |

`clarification_turn_2` stays out: it is another wording of the same clarification on the same
target, sometimes word for word ("Do you mean what container?" in both), not a second step.
Including it would count one dialogue point twice.

| | Examples | Positive | Positive rate | Raw rows |
|---|---|---|---|---|
| Exp 16 test | 356 | 75 | 21.1% | 488 |
| **Exp 17 test** | **522** | **75** | **14.4%** | **658** (285 earlier + 203 targets + 170 replies) |

Positives are unchanged; only the negatives grow (+166 examples after merging). Of the 166 added
replies, 134 are not questions (bare "Yes"/"No", fragments like "The city.") and 32 are
self-contained questions ("No, I mean where did they find the treasure?"). No reply was removed or
relabelled: choosing which replies look ambiguous is the judgement the model is being tested on.
Adding them creates no new label conflicts (no reply text matches an earlier or target question
in the same story).

## 2. Validation is built with the test's recipe

| | Exp 16 | Exp 17 |
|---|---|---|
| Validation stories | 10% of P per seed, shared by both sources | unchanged |
| Real validation rows | the one sampled dialogue's turns | every entry of those stories: earlier questions, target, replies; Max |
| Synthetic validation rows | the one sampled record's turns | every record of those stories: earlier questions, ambiguous question, all branch replies; Max |

At scale 400 (31 validation stories), per seed:

| Seed | Real validation | Synthetic validation | Test |
|---|---|---|---|
| 42 | 187 rows, 13.9% | 374 rows, 19.5% | 14.4% |
| 43 | 177 rows, 13.0% | 443 rows, 20.8% | 14.4% |
| 44 | 198 rows, 11.1% | 395 rows, 20.5% | 14.4% |
| 45 | 186 rows, 14.0% | 348 rows, 21.6% | 14.4% |
| 46 | 184 rows, 14.7% | 368 rows, 20.9% | 14.4% |

Both sources now sit near the test's 14.4%, against Exp 16's ~44% vs 21%. The threshold is still
tuned on validation only.

16 of the 312 stories give no real validation rows: the quality filter removes all their
ambiguous entries and they have no non-ambiguous entry. That is 0–2 empty stories per seed; the
notebook checks that validation is never empty.

## 3. Per-example test predictions are saved

Saved for analysis only, never for choosing a threshold. They allow:

- re-scoring the Exp 16 test without retraining, since it is an exact subset of the Exp 17 test
  (the 356 rows that are earlier questions or targets). This showed that the Exp 17 gap comes from
  the added replies (`results.md`);
- bootstrap confidence intervals, and example-level paired tests between sources, which have more
  power than tests on 5 seed means (not run yet).
