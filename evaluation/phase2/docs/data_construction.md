# Data construction (Exp 16–20)

How the training, validation and test data for Exp 16–20 are built, matching the code in
`../code/build_data/` and the notebooks in `../code/notebooks/`. The task and labels are defined in
`task_and_metrics.md`. The full design record, with every decision and the measurements behind
it, is `matched_setup.md` (question only) and `fullctx_challenges.md` (full context).

Every count below is asserted by the builders or the notebooks when they run, so a silent change
in the data fails loudly.

## What produces what

```
1. coqa_abg_train.json + outputs/collapsed_datasets/
   + kept_ids.txt                      ──[ build_qonly_pools.py / build_fullctx_pools.py ]──►  training pools + validation pools + master_ids.txt
2. coqa_abg_test.json + test_ids.txt   ──[ build_qonly_test.py / build_fullctx_test.py ]────►  pool-A test set        (Exp 17 / 18)
3. coqa_abg_test.json                  ──[ build_qonly_test_all.py / build_fullctx_test_all.py ]──►  all-stories test set (Exp 19 / 20)
4. pools + one test set                ──[ notebook, per seed ]─────────────────────────────►  validation split, one dialogue per story, training, evaluation
```

Steps 1–3 are deterministic and run once (output in `outputs/phase2/`). Everything that depends on
a seed happens in step 4, inside the notebook, so changing seeds never needs new data.

## Sources

| File | What it holds | Role |
|---|---|---|
| `data/external/coqa_abg_train.json` | 6,468 Abg-CoQA entries. One entry = one target question with 1–2 earlier question-answer pairs, marked `ambiguous` or `non_ambiguous`. Entry id = `<story>|<target turn>|<history length>`. | Real training dialogues |
| `outputs/collapsed_datasets/` | Our pipeline's final output: 851 records over 315 stories. One record = one ambiguous relation: the ambiguous question, the clarification question, and one branch per option (reply, final answer, prior turns). | Synthetic training dialogues |
| `outputs/stories/` | Story texts written by the pipeline. | Story text for synthetic rows |
| `data/external/coqa_abg_test.json` | 1,055 Abg-CoQA test entries over 500 stories, no overlap with the training stories. | Test dialogues |
| `data/dataset-prep/non-temporal_curation/kept_ids.txt` | 474 curated training-story ids, ambiguity not about time, in order. | Story pool and scale axis |
| `../code/build_data/test_ids.txt` | Temporal marks on the 107 test stories that have an ambiguous turn: 82 `no`, 25 `yes`. | Defines test pool A |

## The story pool

For a scale N, the story pool **P** is every story that is:

1. among the first N ids of `kept_ids.txt`, and
2. has at least one synthetic record, and
3. has at least one real entry marked `ambiguous` (after removing 5 bad entries, below).

| Scale (first N ids) | 100 | 150 | 200 | 250 | 300 | 350 | 400 |
|---|---|---|---|---|---|---|---|
| Stories in P | 82 | 126 | 167 | 209 | 250 | 282 | 312 |

P stops growing at 312 because only 315 stories have any synthetic record, which is why 400 is the
last scale.

**The 5 removed entries (`DUP_SKIP`).** Five real entries ask their target question again, word for
word, as one of their own earlier turns ("Another?", "And another?", "for what?", …). The same
input would then carry label 0 and label 1 inside one dialogue, so these 5 entries are dropped.
This removes 2 stories from P at scale 400.

## Training data

Each source offers, per story, a set of **candidate dialogues**:

| Source | One candidate dialogue = | Rows it gives |
|---|---|---|
| real | one `ambiguous` entry | each earlier question → 0, the target question → 1 |
| syn | one record (one ambiguous relation) | each prior-turn user question → 0, the ambiguous question → 1 |

The builders write *every* candidate into a **pool**: 820 real rows (367 dialogues) and 2,197
synthetic rows (846 dialogues), over the 312 stories. A pool is not a training set: the same
question can appear in several candidates.

Per seed, the notebook then draws **exactly one candidate dialogue per story per source**, by a
seeded hash. So:

- both sources train on the same stories, one dialogue each;
- every sampled dialogue has exactly one positive, so **train positives = number of training
  stories** — asserted on every run;
- replies to the clarification are **not** used for training (they enter validation and test
  only);
- a sampled training set never holds the same input with two labels — asserted.

Synthetic dialogues are a little longer, so the sources are matched on dialogues, not rows: at
scale 400, real gives ~693 rows per seed and synthetic ~794 (+14.6%).

## Validation data

Per seed, **10% of P's stories** are held out for validation — the same stories for both sources
— and never used for training. Their rows come from separate **validation pools**, built with the
*test's* recipe (everything the story contains, see below), so validation looks like the test:

| Validation pool | Question only | Full context |
|---|---|---|
| real | 1,949 rows, 13.5% positive | 2,470 rows, 11.3% positive |
| syn | 4,119 rows, 20.7% positive | 4,212 rows, 20.1% positive |

The synthetic validation pool includes every branch reply, labelled 1 only if it leads to a
further clarification (7 rows in the whole corpus). Validation is used to pick the best checkpoint
and the decision threshold (`training_method.md`); no test statistic is ever used for either.

*Exp 16 differed here:* its validation was cut from the sampled training dialogues, so it was
39–45% positive against a 21% test, and the tuned threshold fired on almost everything. Exp 17
fixed this; the current builders produce only the Exp 17 form.

## Test data

Two test sets, each in two serializations:

| | Pool A (Exp 17, 18) | All stories (Exp 19, 20) |
|---|---|---|
| Stories | the 82 marked `no` in `test_ids.txt` | all 500 in the test file |
| Entries | 217 → 203 after the quality filter | 1,055 → 1,037 |
| Raw rows | 658 = 285 earlier questions + 203 targets + 170 replies | 2,726 = 1,457 + 1,037 + 232 |
| Question only | 522 examples, 75 positive (14.4%) | 2,095 examples, 100 positive (4.8%) |
| Full context | 645 examples, 78 positive (12.1%) | 2,674 examples, 105 positive (3.9%) |

How a test set is made:

1. **Quality filter** (test only, as in Exp 8–15): drop an `ambiguous` entry if its clarification
   has fewer than 2 answer branches, or any answer is "Unknown".
2. **One row per user turn** of every remaining entry, ambiguous and not:
   - earlier questions → 0 (assumed)
   - the target question → 1 if the entry is `ambiguous`, else 0 (annotated)
   - each user reply to the clarification (`clarification_turn.answers[].clr_ans`) → 0 (assumed).
     Replies are parallel alternatives at the same point, never chained.
   - `clarification_turn_2` is left out: it is another wording of the same clarification, not a
     second step.
3. **Resolve duplicates.** Abg-CoQA entries of one story are slices of one conversation with
   different history lengths, so the same question appears several times — sometimes ambiguous
   with one earlier turn and resolved with two.
   - *Question only*: the history is not in the input, so these become identical inputs. They are
     collapsed to one example per (story, question text), labelled 1 if the turn is ever an
     ambiguous target ("Max"). 30 such groups had opposite labels in pool A.
   - *Full context*: the history is in the input, so most stay distinct (only 13 rows collide in
     pool A). Where they do, **the annotated label wins** over an assumed 0.

**Known label noise.** About 7 replies in pool A are themselves underspecified ("Yes, where?",
"Which insect?") and arguably mislabelled 0; 5 of them survive into the question-only test (1.0%). They are documented, not removed: deciding
which replies are ambiguous is exactly the judgement under test.

## Worked example

### Training rows — one story, both sources

Story `3mrnmeiqw56412sizp4x2hhph8pldd` (Ann Arbor, in pool P), story text shortened:

> Ann Arbor was founded in 1824, named for wives of the village's founders and the stands of Bur
> Oak trees. … The local Ojibwa named the settlement kaw-goosh-kaw-nick, after the sound of Allen's
> sawmill.

Each source has one candidate dialogue for this story, so every seed that trains on this story
samples the same pair (on seeds where it is held out for validation, it is not trained on).

**Real** (Abg-CoQA entry `…|13|2`), question only:

| Label | Input after `[CTX] story` |
|---|---|
| 0 | `[USR] When was the town named?` |
| 0 | `[USR] Did they ever change the spelling?` |
| 1 | `[USR] What was it named after?` |

**Synthetic** (our record for relation `NAMED_AFTER`), question only:

| Label | Input after `[CTX] story` |
|---|---|
| 0 | `[USR] How much did the 640 acres of land sell for?` |
| 0 | `[USR] What is the name of Elisha Walker Rumsey's wife?` |
| 1 | `[USR] What is the town named after?` |

Both sources ask the same ambiguous question: "the town" could be Ann Arbor or kaw-goosh-kaw-nick,
which were named after different things.

The same synthetic positive row in **full context**:

```
[CTX] Ann Arbor was founded in 1824, …
[USR] How much did the 640 acres of land sell for?
[ASST] The 640 acres of land were purchased for $800.
[USR] What is the name of Elisha Walker Rumsey's wife?
[ASST] His wife was named Ann.
[USR] What is the town named after?
```

### Test rows — one pool-A story

Story `32ktq2v7rdfc4uxmnl0agydoqpmm9f`, all its test rows:

| Source | Label | Question-only input after `[CTX] story` |
|---|---|---|
| earlier question | 0 | `[USR] Did that hurt him?` |
| target | 1 | `[USR] How?` |
| reply to clarification | 0 | `[USR] No, how was his body hurt?` |
| reply to clarification | 0 | `[USR] Yes.` |

In full context the first reply reads:

```
[CTX] story …
[USR] Did that hurt him?
[ASST] Yes
[USR] How?
[ASST] Are you asking how he was hurt?
[USR] No, how was his body hurt?
```

Note what full context exposes: every reply row contains the clarification question, which only
ambiguous dialogues have. This, and turn depth, are the shortcuts discussed in
`fullctx_challenges.md`.

## Question only vs full context

Training rows are **the same occurrences** in both modes — same pools, same counts (820 / 2,197),
same sampling. Only the string the model reads changes:

| | Question only | Full context |
|---|---|---|
| Row field | `target_only_text` | `input_text` |
| Input | `[CTX] story` / `[USR] question` | `[CTX] story` / every earlier `[USR]` and `[ASST]` turn / `[USR] question` |
| Test duplicates | collapsed, label = Max | kept apart; annotated label wins on collisions |

So any difference between Exp 17 and 18 (or 19 and 20) comes from the input representation alone.

## Who does what

| Step | Done by | Depends on the seed? |
|---|---|---|
| Story pool, `DUP_SKIP`, training pools, validation pools | `build_qonly_pools.py`, `build_fullctx_pools.py` | No |
| Pool-A test sets | `build_qonly_test.py`, `build_fullctx_test.py` | No |
| All-stories test sets | `build_qonly_test_all.py`, `build_fullctx_test_all.py` | No |
| Validation-story split, one-dialogue-per-story sampling, invariant checks | the notebook | **Yes** |

How to run the builders: `../README.md` → "Rebuilding the data".
