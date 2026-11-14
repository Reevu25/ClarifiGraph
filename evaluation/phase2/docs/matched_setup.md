# Matched real-vs-synthetic evaluation — setup spec

> **Design record.** This is the spec and decision log written while building Exp 16 and revised
> for Exp 17, kept as written. For the current method in plain form read `data_construction.md`;
> for results, `results.md` and `experiment_ledger.md`. Raw result files it names are not included
> in this repo.

**Status:** **run and logged** (Exp 16). Kaggle kernel `clarifigraph-ambiguity-qonly-matched` v1,
70/70 runs, 2.43h, zero errors, every invariant assert passed. Results and
write-up in `experiment_ledger.md` Exp 16.

**Outcome, and the design flaw it exposed.** The run executed exactly as specified, but four of the
five metrics are uninformative: train/val are 39-45% positive by construction (one positive per
sampled dialogue) while the Max-collapsed test set is 21.1%, so the val-tuned threshold fires
near-indiscriminately on test. Precision came out at the test base rate (0.208-0.226) in all 14
configs and **every trained model lost to the majority baseline on macro-F1**. The prediction in this
plan that "class weighting and the val-tuned threshold absorb it" was wrong - they amplify it.
PR-AUC, being threshold-free, is unaffected and is the one usable column (synthetic beats real at
6/7 scales).

**Correction.** An earlier version of this line proposed "set the threshold from the test prior".
That is **test leakage** and is not done. The real defect is that val and test were built by
*different recipes*, so val was never a miniature of test. Exp 17 fixes the val construction, not
the threshold - see the revision below. The threshold is still tuned on val only.

**Superseded by the Exp 17 revision below.** Everything from "Configuration" down describes the
Exp 16 design; the revision states what changed.

**Exp 17 is run and logged.** Kernel `clarifigraph-ambiguity-qonly-matched` v2, 70/70 runs, 2.37h,
zero errors, every invariant passed. Results and write-up in `experiment_ledger.md` Exp 17
(per-example test probabilities were saved for the first time). The val fix worked - real's pinned
over-firing is gone - and synthetic separates from scale 250 onward (1.44-1.48x the PR-AUC floor vs
real's 1.04-1.13x, paired p<0.05 at two scales). But re-scoring on Exp 16's identical 356-example
subset shows the separation comes from the **test** change, not the val change (mean delta -0.006).

| Built | |
|---|---|
| `build_qonly_test.py` | run -> `data_qonly/qonly_test.jsonl` (356 examples, 75 pos, 21.1%, 78 stories) |
| `build_qonly_pools.py` | run -> `real_pool.jsonl` (820 rows), `syn_pool.jsonl` (2,197 rows), `master_ids.txt` |
| `notebooks/qonly/train_qonly.ipynb` | 18 cells, syntax-clean, data path + majority baseline + grid + aggregation dry-run against the real files |

Every number below was asserted by the builders at write time, so a silent data change fails loudly
rather than passing quietly.

---

# Revision for Exp 17

Three changes. Training data construction is **untouched**.

## 1. Test set takes the entirety of user turns in the file

`coqa_abg_test.json` holds exactly four user-turn-bearing fields. Exp 16 used two of them:

| Field | Speaker | Exp 16 | Exp 17 |
|---|---|---|---|
| `history_turns[].question` | user | in | in |
| `target_turn.question` | user | in | in |
| `clarification_turn.answers[].clr_ans` | user | **out** | **in**, label 0 |
| `clarification_turn_2.answers[].clr_ans` | user | out | **out** - see below |
| `clarification_turn.question` | assistant | out | out |
| `history_turns[].answer`, `target_turn.answer`, `org_ans*` | assistant | out | out |

**`clarification_turn_2` stays out.** It is not a second hop in the dialogue - it is an *alternative
wording of the same clarification*, branching off the same target turn, sometimes word-for-word
identical to `clarification_turn` (e.g. one entry has both as "Do you mean what container?").
Including it would double-count one dialogue state.

| | examples | positive | base rate | raw rows |
|---|---|---|---|---|
| Exp 16 test | 356 | 75 | 21.1% | 488 |
| **Exp 17 test** | **522** | **75** | **14.4%** | **658** (285 history + 203 target + 170 clr_ans) |

Built and asserted. By source after Max: 204 history, 152 target, 166 clr_ans.

Positives are unchanged - this is purely a larger, more varied negative class (+166 rows).

**No curation.** Every `clr_ans` is labelled 0, including bare "Yes"/"No". Filtering by "which of
these look ambiguous" would require exactly the judgement the classifier is being tested on, which
would bake an unvalidated model opinion into the ground truth. Composition of the 166 added rows,
all judgement-free counts:

| | rows |
|---|---|
| not questions (bare Yes/No, elliptical fragments like "The city.", "Haye.") | 134 |
| self-contained questions ("No, I mean where did they find the treasure?") | 32 |

**Known label noise, documented not filtered.** A hand read of the 60 distinct question-shaped
replies found **~7 (1.3% of the test)** that are genuinely underspecified as standalone inputs and
so are arguably mislabelled at 0 - `"Yes, where?"`, `"Yes, does he?"`, `"Yes, was he?"`,
`"Yes, what was his name?"`, `"Yes, where is it located?"`, `"Which insect?"`, and
`"No, I mean what countries border it?"` (whose "it" reproduces the very ambiguity the reply was
meant to resolve). A further ~21 carry an unresolved pronoun that the story usually disambiguates.
This bias is **one-directional**: it penalises a model that correctly flags them. At ~1.3% the
expected PR-AUC cost is -0.016 to -0.030, against real-vs-synthetic gaps of +0.013 to +0.066 - small
enough not to flip a result, large enough to blur the smallest ones. Recorded as a caveat; **not**
used to drop any row.

**Keys and ids.** Grouping for Max is on `(story_id, question_text)`; `turn_id` is never a key, so a
`clr_ans` can never overwrite a history or target turn. Verified: **0** `clr_ans` texts collide with
a history or target question in the same story, so adding them creates **0 new label conflicts**
(total stays at 30, all pre-existing). Rows carry a `source` field (`history` / `target` / `clr_ans`);
a `clr_ans` row reuses its parent target's `turn_id` rather than inventing an incremented one.

## 2. Validation is rebuilt to mirror the test recipe

Exp 16's val was a slice of the *sampled training dialogue*, so it sat at 39-45% positive against a
21.1% test. That mismatch - not the threshold rule - is what made four metrics uninformative.

The Exp 16 structure is kept: **val stories are a seeded 10% of `P`, the same set for both arms, and
each source builds its val rows from its own data.** Only *what those stories produce* changes -
everything, instead of one sampled dialogue:

| | Exp 16 | Exp 17 |
|---|---|---|
| val stories | seeded 10% of `P`, shared by both arms | **unchanged** |
| val_real rows | the one sampled dialogue's turns | **all entries** of those stories: history + target + `clr_ans`, Max |
| val_syn rows | the one sampled record's turns | **all records** of those stories: prior turns + ambiguous question + branch replies (recursive), Max |

Measured at a 31-story holdout:

Val pools as built: **real_val_pool** 1,949 rows / 13.5% positive / 296 stories;
**syn_val_pool** 4,119 rows / 20.7% positive / 312 stories. Sliced to the seed's 31 val stories
at scale 400:

| seed | val_real | val_syn | test |
|---|---|---|---|
| 42 | 187 ex, 13.9% | 374 ex, 19.5% | 14.4% |
| 43 | 177 ex, 13.0% | 443 ex, 20.8% | 14.4% |
| 44 | 198 ex, 11.1% | 395 ex, 20.5% | 14.4% |
| 45 | 186 ex, 14.0% | 348 ex, 21.6% | 14.4% |
| 46 | 184 ex, 14.7% | 368 ex, 20.9% | 14.4% |

Both arms now sit near the test's 14.4%, against Exp 16's 44% vs 21%.

The real val pool covers 296 of 312 stories: 16 stories have every ambiguous entry removed by the
quality filter and no non-ambiguous entry, so they yield no real val rows. At a 31-story holdout
that is 0-2 empty stories per seed; the notebook asserts val is non-empty.

**Branch turns enter val, never training.** Deliberate: val's job is to mirror test, training's job is
the matched comparison. The synthetic val's recursive walk labels a reply **1** when it leads to a
further clarification (7 such rows across the corpus) and 0 otherwise.

**The threshold is still tuned on val only.** No test statistic - not labels, not the base rate -
ever informs a modelling decision.

## 3. Per-example test probabilities are saved

Not for threshold selection. Four uses, all post-hoc analysis:

- **Recovers the history+target-only view for free.** The 356-example Exp 16 test is an *exact
  subset* of the 522 - verified on the built file: filtering to `source in {history, target}`
  gives exactly 356 rows and 75 positives - so metrics on it can be recomputed from the saved
  probabilities without retraining. That answers "does the conclusion
  depend on the `clr_ans` rows?" with no extra run.
- Unblocks the parked bootstrap-CI thread in `experiment_ledger.md`, which is blocked on exactly this.
- Enables example-level **paired** significance tests between real and synthetic, rather than tests
  on 5 seed means - more power at the same n, which matters for +0.013 gaps.
- Error analysis: where real's over-firing concentrates.

~522 floats x 70 runs, about 300 KB.

## Built and verified

| | |
|---|---|
| `qonly_test.jsonl` | 522 ex, 75 pos, 14.4%, 78 stories. `clr_ans` colliding with a history/target turn: **0** |
| `real_pool.jsonl` / `syn_pool.jsonl` | 820 / 2,197 rows - **unchanged from Exp 16** |
| `real_val_pool.jsonl` / `syn_val_pool.jsonl` | 1,949 / 4,119 rows |
| notebook | 18 cells, syntax-clean; data path + baseline + 70-run grid + aggregation dry-run against the real files, every invariant live |

Invariants asserted on all 70 runs: train positives == train story count (both arms); train and val
stories disjoint; val non-empty; no identical training input with two labels. Note the Exp 16 assert
"val positives == val story count" is **removed** - val no longer comes from sampled dialogues, so
that identity no longer holds.

## What is NOT changing

- Training data construction: one sampled dialogue per story, prior turns + target turn, **no branch
  replies**, `DUP_SKIP` applied. Pools stay at 820 / 2,197 rows.
- Scales, seeds, `P`, model, loss, class weighting, checkpoint-by-val-PR-AUC.
- `convert_data.py` remains forbidden.

---

## Configuration

```
INPUT   = question-only:   x = [ story_text , user_turn_question_k ]
          k = index of the USER TURN being evaluated
          -> one example per user turn, for every user turn in the dialogue

LABEL   y = 1  if turn k is the target turn AND the dialogue is ambiguous
        y = 0  otherwise  (prior turns; and target turns of non-ambiguous dialogues)

TRAIN   coqa_abg_train.json  (+ synthetic pipeline output)
TEST    coqa_abg_test.json   -- separate file
SCALES  100 150 200 250 300 350 400   (story-count checkpoints)
SEEDS   5                             (42..46)
```

The `y = 0` case "target turns of non-ambiguous dialogues" arises **only in TEST**. Training samples
`ambiguous` dialogues exclusively, so every sampled target turn is a positive.

---

## TRAINING

### Step 0 — Story pool `P`

```
P <- stories satisfying ALL of:
       (1) has "ambiguous"-field dialogues whose story index is in REAL
       (2) non-temporal  -> present in kept_ids.txt (474 ids)
       (3) within the scale slice: the first N ids of that list  (make_scale_ids.py)
       (4) story index present in BOTH real and synthetic, each with >= 1 dialogue
       (5) within those stories, keep only REAL dialogues carrying the "ambiguous" field,
           minus the 5 DUP_SKIP entries (see "Label conflicts")
```

`P` is re-derived per `scale`; `n = |P|`. Measured sizes are in "Measured: the story pool `P`".

### Step 1 — Per-seed matched training sets

```
for seed in SEEDS:

    val_ids <- seeded_val_split( P , seed , frac = 0.10 )   # story-level, SAME for both sources
    D_real <- [] ;  D_syn <- []

    for story s in P:                      # exactly ONE dialogue pair per story
        d_r <- sample_one( REAL ambiguous dialogues of s , seed )
        d_s <- sample_one( SYNTHETIC dialogues of s      , seed )

        for k in user_turns(d_r):
            D_real += ( x = [s.text, d_r.question_k] , y = 1 if k is target else 0 )
        for k in user_turns(d_s):
            D_syn  += ( x = [s.text, d_s.question_k] , y = 1 if k is target else 0 )

    # each D_* then splits by story: s in val_ids -> val, else -> train
```

---

## TESTING

### Step 2 — Test set (built ONCE, fixed, reused by every seed)

```
P_test <- the 82 stories marked ' : no' in test_ids.txt
          (non-temporal AND ambiguity-marked = pool A; see Decisions locked #1)

# QUALITY FILTER (Exp 8-15 convention) -- drop the WHOLE entry:
#   ambiguous AND (<2 clarification branches OR any Unknown org_ans/clr_ans)
# 217 entries -> 203 kept  (6 single_branch, 8 unknown_answer dropped)

raw <- []
for story s in P_test:
    for every KEPT REAL dialogue d in s:             # ambiguous AND non-ambiguous
        for k in user_turns(d):
            raw += ( x = [s.text, d.question_k] ,
                     y = 1 if (k is target AND d.ambiguity == "ambiguous") else 0 )
# -> 488 raw rows = 285 history + 203 target

# MAX: entries of one story are history-length slices of ONE dialogue, so the same
# question recurs across entries, sometimes with opposite labels. Collapse to one
# example per (story, question text), label = max.   488 raw rows -> 356 examples.
D_test <- collapse_max( raw , key = (story, question_text) )

# story_id is the PREFIX of the entry id:  "<story>|<target_turn_id>|<history_len>"
#   story_id = entry.id.split("|")[0]
```

---

## Step 3 — Train and evaluate (inside the seed loop)

```
    for source in { real , syn }:
        model <- train( D_source , seed )
        metrics[scale][seed][source] <- evaluate( model , D_test )
```

## Step 4 — Report

```
for each scale, for each source:  aggregate over SEEDS -> mean +/- std
```

---
---

# Open concerns

### 1. Matching is at dialogue level, not example level

One dialogue per story per source is matched, but a dialogue expands into as many examples as it
has user turns, and the two sources differ.

Measured at scale 400 (|P| = 312 after `DUP_SKIP`), mean over the 5 seeds actually used:

| Source | Rows per seed | Per-seed spread |
|---|---|---|
| real | **693** | 692-695 |
| synthetic | **794** | 791-800 |

The residual gap is **+14.6% synthetic**, not the ~3.3x volume gap of Exp 10-15. Real Abg-CoQA
dialogues carry 1-2 history turns and ~74% of synthetic records carry 2 prior turns, so the two land
close. Small enough to report as a caveat rather than engineer around.

### 2. Using the whole test file makes ambiguous turns very rare - RESOLVED, pool A chosen

Only stories containing an ambiguous turn were ever marked temporal / non-temporal (82 marked
`no`, 25 marked `yes`). The other 393 were never marked — they are all "non-ambiguous" stories.
Every turn they would add is therefore a non-ambiguous example: **1,857 more turns, none of them
ambiguous.**

| Test pool | Stories | Ambiguous turns (y=1) | Non-ambiguous turns (y=0) | Ratio | Base rate |
|---|---|---|---|---|---|
| **A** — the 82 marked `no` | 82 | 92 | 430 | 1 : 4.7 | 17.6% |
| **B** — A + the 393 unmarked | 475 | 92 | 2,287 | 1 : 24.9 | 3.9% |
| *what the 393 add* | +393 | **+0** | **+1,857** | — | — |

So the choice is really: is an ambiguous turn 1-in-6 of the test set, or 1-in-26?

This matters because precision, F1 and PR-AUC all depend on how common the positive class is. The
same model scores very differently on A than on B — not because it got better or worse, but
because the mix changed. On B, a model that never predicts "ambiguous" is already right 96% of the
time.

---
---

# Build plan

## Decisions locked

1. Test pool = **A** (the 82 non-temporal ambiguous-marked stories, all their dialogues). The 393
   non-ambiguous-marked stories are left out.
2. **Question-only only.** No full-context arm, so no `input_text`, no `[ASST]` turns, no dialogue
   serialization.
3. **Label rules.** Test = **Max** on `(story, question text)`. Train = dialogue-relative
   (history -> 0, target -> 1) with the 5 dup candidates dropped. See "Label conflicts" below.
4. **Quality filter on TEST only**, exactly as Exp 8-15 did: drop an `ambiguous` entry if it has
   <2 clarification branches or any `Unknown` `org_ans`/`clr_ans`. The real *training* side is
   **not** filtered - that asymmetry is inherited deliberately from `build_abg_test_v2.py`
   (filtered) vs `build_abg_train.py` (explicitly unfiltered).
5. **`convert_data.py` is forbidden** - not imported, not copied, not consulted. Its jitter and
   hard-negative-reply logic are full-context devices, irrelevant here, and must not be inherited
   by accident.

## What the ban actually costs

`convert_data.py` is not the only casualty. The entire existing builder chain imports from it:

```
convert_data.py                 FORBIDDEN
  ^-- build_abg_test.py         imports CTX, USR, OUT_DIR, STORIES_DIR,
  |                                     COLLAPSED_DIR, STORY_ID_FILTER, serialize
  +-- build_abg_test_v2.py      imports build_example, norm, degenerate_reason  <- from build_abg_test
  +-- build_abg_train.py        imports build_example, norm, training_story_ids <- from build_abg_test
```

So **all four builders are out**. Every jsonl-producing script gets written fresh. That also
settles the old D3 (rebuild the real side to per-user-turn): yes, unavoidably.

## Reusable as-is

| File | What it does | Why it is clean |
|---|---|---|
| `make_scale_ids.py` | Slices the 474-id master list to the first N -> `scale_ids/<N>.txt`. | Self-contained. Only *mentions* `convert_data.py` in a printed next-step hint. Already run for 100-400; the files exist. |
| `kaggle_qonly/ambiguity_modernbert_qonly.ipynb` | ModernBERT-base, class-weighted CE, checkpoint by val PR-AUC (patience 2), threshold tuned on val then frozen, all 5 metrics with per-seed values, seed-major loop. | The **model/metric code** is reused unchanged. The scaffolding changes - see "Notebook" below: wall-clock guard and incremental save removed, `dedupe_target_only()` off, val split + `sample_one` added. |

Rows carry five fields: `story_id`, `dialogue_id`, `turn_id`, `label`, `target_only_text`. The model
code uses `target_only_text` and `label`; `story_id` and `dialogue_id` drive the val split and
sampling; `turn_id` is provenance only.

## Schema constants we restate (not import)

Two string literals, so the tokenizer sees the same surface form as Exp 8-15:

```python
CTX, USR = "[CTX]", "[USR]"
target_only_text = f"{CTX} {story_text}\n{USR} {question}"
# both halves whitespace-normalised with " ".join(x.split())
```

## Data sources

| File | What it holds | Use here |
|---|---|---|
| `coqa_abg_train.json` | 6,468 entries; 628 stories have >=1 ambiguous entry. Entry id = `story|target_turn_id|history_len`. Fields: `story`, `history_turns[{turn_id,question,answer}]`, `target_turn{turn_id,question}`, `ambiguity`. | Real **training** dialogues. |
| `coqa_abg_test.json` | 1,055 entries / 500 stories, same schema, different CoQA split (0 overlap with the 628 pool). | Real **test** dialogues. |
| `outputs/collapsed_datasets/collapsed_dataset_<id>.json` | 369 files, **851 records**, 2,067 branches. A record = one ambiguous relation: `story_id`, `target_relation`, `ambiguous_user_question`, `clarification_question`, `branches[{reply, final_answer, prior_turns}]`. `prior_turns` is a flat `[{speaker,text}...]` list inside each branch and is branch-independent (4 entries = 2 Q/A pairs). 315 stories have >=1 record. | Synthetic **training** dialogues. |
| `outputs/stories/story_<id>.txt` | 784 raw story texts, all from the train-side pool. | The `[CTX] story` half of **synthetic** rows only. |

**Where story text comes from.** Verified: **0 of the 82 pool-A test stories exist in
`outputs/stories/`** (they come from a different CoQA split), so the test builder must read the
`story` field out of `coqa_abg_test.json`. On the train side both sources are safe either way - all
312 stories in `P` have byte-identical text in `coqa_abg_train.json` and `outputs/stories/` after
whitespace normalisation, so real reads the JSON field and synthetic reads the txt file with no
mismatch in the shared `[CTX]` half.

## Temporality filters - two files, two story universes, never conflict

| File | What it holds | Use here |
|---|---|---|
| `test_ids.txt` | 107 lines, `<story_id> : no|yes` - 82 `no`, 25 `yes`. Test-file stories only. | Pool-A test filter: keep the 82 `no`. |
| `data/dataset-prep/non-temporal_curation/kept_ids.txt` | 474 plain ids, already non-temporal. Train-file stories. | Train filter (2), and the scaling axis. |

## Measured: the story pool `P`

`P` = first-N of the 474 list, intersected with (synthetic has >=1 record) and (real has >=1
ambiguous entry that survives `DUP_SKIP`).

| Scale | `P` | after `DUP_SKIP` | val stories (10%, re-drawn each seed) | train stories |
|---|---|---|---|---|
| 100 | 82 | 82 | 8 | 74 |
| 150 | 126 | 126 | 13 | 113 |
| 200 | 167 | 167 | 17 | 150 |
| 250 | 210 | 209 | 21 | 188 |
| 300 | 251 | 250 | 25 | 225 |
| 350 | 284 | 282 | 28 | 254 |
| **400** | **314** | **312** | **31** | **281** |

`DUP_SKIP` costs 2 stories at scale 400: two of the five dropped entries are their story's only
ambiguous candidate, so those stories leave `P`. The third such story sits at position 420, outside
every scale we run. `P` saturates at 312 - only 315 stories have any synthetic record - which is why
400 is the last checkpoint. Synthetic generation never ran past 400 either.

## Label conflicts: why test needs a rule and train does not

Abg-CoQA entries are **not separate dialogues**. Each story has one underlying CoQA dialogue, and
each entry is a (target turn, history length) slice of it. One real story, its two entries for
target turn 8:

```
entry ...|8|1   hist_len=1  -> ambiguous
      hist  t7  Q: Is Whitetail young or old?                  A: old
      TARGET t8 Q: How is the breeze personified?

entry ...|8|2   hist_len=2  -> non_ambiguous
      hist  t6  Q: Who else does he have to be careful around? A: Reddy Fox and others
      hist  t7  Q: Is Whitetail young or old?                  A: old
      TARGET t8 Q: How is the breeze personified?
```

Same question, opposite verdicts - with one prior turn the referent is open, with two it is
resolved. Both annotations are correct. Under question-only the input is `[CTX] story [USR] question`
either way, so the history that decides the label is not in the input.

Whether this is a problem depends entirely on how many entries the split pools.

### Test - all dialogues pooled, so a rule IS needed

Step 2 takes **every** entry of the 82 pool-A stories, so the same turn appears once per entry.
Applied to the story above: `|8|1` gives t7=0, **t8=1**; `|8|2` gives t6=0, t7=0, **t8=0**. Turn 8
now exists twice with opposite labels.

Measured over the **488 raw rows** (one per user turn, the 203 quality-filtered entries), before any
resolution:

| Cause | What it is | Groups | Rows involved | % of 488 |
|---|---|---|---|---|
| **B** | same `turn_id`, `ambiguous` in one entry, `non_ambiguous` in another (history length differs) | 26 | 58 | **11.9%** |
| **A** | an ambiguous target turn also appears as *history* (label 0) in another entry | 3 | 6 | 1.2% |
| **C** | two different `turn_id`s share identical question text | 1 | 3 | 0.6% |
| **total contradictory** | | 30 | **67** | **13.7%** |
| *(context)* duplicate rows, any label | same input repeated | - | 132 | 27.0% |

**Decision: Max** - one example per `(story, question text)`, label 1 if the turn is ever an
ambiguous target. Chosen over dropping the contested turns because dropping distorts the class
balance:

| Option | Examples | y=1 | Base rate |
|---|---|---|---|
| raw, unresolved | 488 | 78 | 16.0% |
| **Max on `(story, question text)` - chosen** | **356** | **75** | **21.1%** |
| Max on `(story, turn_id)` | 360 | 75 | 20.8% |
| longest-history-wins | 360 | 57 | 15.8% |
| drop the 26 contested turns | 334 | 49 | 14.7% |

Cause C is not fixable by any keying rule - question-only strips turn position, so the two turns
have identical input whatever we do. At 1 case, it is reported as a ceiling artifact, not fixed.

### Train - one dialogue sampled, so no rule is needed

Step 1 samples **one** entry per story per seed, and only entries marked `ambiguous` are eligible.
On the story above: the candidate list is just `|8|1`; `|8|2` is `non_ambiguous`, so it is never
considered. Emitted rows are t7=0 and t8=1. Turn 8 appears **once**. Nothing to reconcile.

The label rule is **dialogue-relative** - `y = 1` iff turn k is the target *and the sampled dialogue
is ambiguous* - so a history turn getting 0 and an ambiguous target getting 1 are both correct by
construction. There is no "better-informed" verdict to contradict, because the other entry is not
in the dataset.

| Cause | Stories hit | % of 474 | Real conflict? |
|---|---|---|---|
| **A** | 0 | 0% | No - history turns correctly get 0; the sibling entry is never sampled |
| **B** | 0 | 0% | No - only `ambiguous` entries are eligible, so the `non_ambiguous` twin never enters |
| **C** | 0 | 0% | No - only one of the two targets is sampled |
| **dup** - the same question text at two turns *inside the one sampled dialogue* | **5** | **1.1%** | **Yes** |

Verified by building a full training set the spec's way, three seeds:

| Seed | Rows | Unique keys | Conflicts | y=1 |
|---|---|---|---|---|
| 42 | 1,061 | 1,057 | **4** | 474 (44.8%) |
| 7 | 1,064 | 1,060 | **4** | 474 (44.7%) |
| 2026 | 1,061 | 1,057 | **4** | 474 (44.8%) |

4 conflicts of ~1,058 keys = **0.4%**, and every one is the dup case - a short question re-asked
later in the same dialogue about a different referent ("Another?", "And another?", "for what?",
"Where was it located?").

**Decision: drop those 5 candidate entries from the sampling pool.** Simpler than a
last-occurrence-wins rule, and 5 of 548 candidates costs nothing.

### Consequence for the notebook

Both sides end up with at most one row per `(story, question text)`, so
`dedupe_target_only()` is switched **off** - there is nothing left for it to collapse. That also
retires `QONLY_DEDUP_LABEL_COLLAPSE.md` (not included in this repo) for this experiment.

## Who does what

The dividing line: **builders do deterministic data hygiene, the notebook does everything that
depends on a seed.**

| File | Responsibility | Seed-dependent? |
|---|---|---|
| `build_qonly_test.py` | Pool-A test set: keep the 82 `no` stories, all their entries, one row per `(story, question text)`, label = **Max**. | No |
| `build_qonly_pools.py` | Candidate pools: every eligible dialogue for both sources, with `dialogue_id` so a whole dialogue can be drawn later. Applies the temporality filter and drops the 5 `DUP_SKIP` entries. | No |
| `notebooks/qonly/train_qonly.ipynb` | Val split, `sample_one_per_story`, train/val assembly, training, evaluation, per-seed metrics. | **Yes - all of it** |

Nothing seeded is precomputed, so adding or changing seeds never requires rebuilding or
re-uploading data.

## Data files - 3 of them

Scale id lists are **nested prefixes** (scale 100 ids subset of 150 subset of ... subset of 400),
so one pool per source covers all seven scales; the notebook filters by the scale's story list.

| File | Contents | Rows |
|---|---|---|
| `data_qonly/qonly_test.jsonl` | fixed test set, quality filter + Max applied | **356** (75 pos, 21.1%, 78 stories) |
| `data_qonly/real_pool.jsonl` | every real candidate dialogue at scale-400 scope | **820** (367 dialogues) |
| `data_qonly/syn_pool.jsonl` | every synthetic candidate dialogue, same scope | **2,197** (846 dialogues) |
| `data_qonly/master_ids.txt` | the 474-id ordered story list; scale N = `ids[:N]` | 474 |

Pool row schema: `{story_id, dialogue_id, turn_id, label, target_only_text}`.

The scaling axis ships as **one** file, `master_ids.txt` (the 474-id ordered list), and the notebook
slices `ids[:N]` - which is exactly what `make_scale_ids.py` does. One file instead of seven
`scale_ids/*.txt` copies, so the upload folder is self-contained and cannot drift from the master.

**A pool is not a dataset - never dedupe it.** It holds *every* candidate dialogue, so the same
question legitimately appears under several `dialogue_id`s. The real pool has 820 rows over 774
distinct `(story, question text)` keys, 4 of which carry both labels (a turn that is an ambiguous
target in one candidate and history in another). Drawing one dialogue per story removes this:
verified **0 conflicts** in the sampled training set at every one of 5 seeds tested
(693-695 real rows each).

Real averages **1.18** candidate dialogues per story, synthetic **2.71**. So on the real side 86% of
stories have a single candidate and the seed barely changes the training set; synthetic genuinely
varies. Real's seed spread comes mostly from model init, synthetic's from init plus sampling - worth
stating in the write-up.

## Builders

### `build_qonly_test.py`

| Function | Does |
|---|---|
| `load_temporal_index(path)` | Parses `<id> : no\|yes` from `test_ids.txt` -> the 82 `no` ids. |
| `degenerate(entry)` | The Exp 8-15 quality filter: returns a drop reason for an `ambiguous` entry with <2 clarification branches or any `Unknown` `org_ans`/`clr_ans`, else `None`. |
| `main()` | 82 `no` stories -> 217 entries -> drop 14 by `degenerate()` -> 203 -> expand to 488 user-turn rows -> group by `(story_id, question text)`, label = max -> **356** examples -> write `qonly_test.jsonl` + counts. `story_id = entry["id"].split("|")[0]`. Story text from `entry["story"]`. |

### `build_qonly_pools.py`

| Function | Does |
|---|---|
| `load_master_ids(path)` | The 474-id non-temporal train list, order preserved. |
| `real_candidates(entries)` | Entries with `ambiguity == "ambiguous"`, minus `DUP_SKIP`. One dialogue each. |
| `syn_candidates(records)` | Every record (= one relation) of the story. `prior_turns` user turns -> 0, `ambiguous_user_question` -> 1. Branch 0 only. |
| `to_row(...)` | Emits `{story_id, dialogue_id, turn_id, label, target_only_text}`. |
| `DUP_SKIP` | The 5 real entry ids whose target text repeats their own history text. |
| `main()` | Walk the 474 list at scale-400 scope, emit both pools + a manifest of counts. |

`CTX`/`USR`, whitespace-norm and `to_row` are ~12 lines duplicated across the two builders rather
than extracted into a shared module - two small independent files beat a layer for two callers.

## Notebook

Reuses `kaggle_qonly/ambiguity_modernbert_qonly.ipynb`'s model code unchanged (ModernBERT-base,
class-weighted CE, checkpoint by val PR-AUC with patience 2, threshold tuned on val then frozen,
all 5 metrics per seed). **Dropped** from the Exp 14/15 scaffolding: the wall-clock guard and
incremental save - this run is ~2.4 h against a ~9 h limit, so there is nothing to salvage.
`dedupe_target_only()` is also off; both sides are already collision-free.

**Majority-class baseline kept** - the floor. Verified across all 70 training sets that the positive
rate runs 38.3%-45.2%, so the majority label is **0** everywhere; the baseline is therefore one
constant prediction against the fixed test set, computed once, with a per-run assert keeping it
honest. On the real test set it scores **PR-AUC 0.211, macro-F1 0.441, accuracy 0.789,
positive-F1 0.000**.

**Position-only probe dropped.** It regresses on `[ASST]`/`[USR]` counts, and every question-only
row has exactly one `[USR]` and zero `[ASST]` - the features are constant, so the probe carries no
information here.

Added: `sample_one_per_story(rows, keep, seed)` - group rows by `(story_id, dialogue_id)`, pick one
`dialogue_id` per story by seeded hash, return **the rows already stored** under it. About 8 lines.
Nothing is re-derived at runtime: a pool row already carries its dialogue's every user turn.

**Metrics are the Exp 8-15 set, unchanged**: PR-AUC (headline), macro-F1, and positive-class
precision / recall / F1 at the val-tuned threshold, with every per-seed value retained.

**How `P` is obtained per scale.** `master_ids.txt[:N]` knows nothing about synthetic availability or
`DUP_SKIP` - those filters are already baked into the pools (a story appears in a pool only if it
survived them). So the notebook intersects at runtime:

```
P = sorted( set(MASTER_IDS[:N]) & real_pool_stories & syn_pool_stories )
```

No scale-specific data files exist. The notebook asserts the result against the known sizes
82 / 126 / 167 / 209 / 250 / 282 / 312 (`EXPECT_P`) as a tripwire - verified passing.

```
test = load("qonly_test")
for scale in SCALES:                        # 7
    keep    = scale_ids[scale]
    P       = stories present in both pools within keep
    for seed in SEEDS:                      # 5
        val_ids = seeded_val_split(P, seed, frac=0.10)   # same for both sources
        for source in (real, syn):          # 2
            d     = sample_one_per_story(pool[source], keep, seed)
            train = [r for r in d if r["story_id"] not in val_ids]
            val   = [r for r in d if r["story_id"]     in val_ids]
            model = train_model(train, val, seed)
            metrics[scale][seed][source] = evaluate(model, test)
```

70 runs, one kernel. Estimated **~2.4 h** from Exp 15's question-only timings
(`seconds ~ 0.253 * n_train + 14.6`).

### Traced: scale 400, seed 42

| | value |
|---|---|
| `P` | 312 stories |
| val stories / train stories | 31 / 281 |
| **real** train | 624 rows, 281 pos (45.0%) |
| **real** val | 69 rows, 31 pos (44.9%) |
| **syn** train | 720 rows, 281 pos (39.0%) |
| **syn** val | 83 rows, 31 pos (37.3%) |
| test (shared, fixed) | 356 rows, 75 pos (21.1%) |

**Assert this every run:** train positives == train story count, and val positives == val story
count, for *both* sources (above: 281 == 281, 31 == 31). One sampled dialogue per story, exactly one
positive per dialogue. If it fails, sampling is broken.

Note the train/test shift: train sits at 39-45% positive against a 21.1% test. Expected - each
sampled dialogue gives one positive plus its 1-2 history negatives. Class weighting and the
val-tuned threshold absorb it; it belongs in the write-up.

### Output naming

| Path | Contents |
|---|---|
| `result_exp_16.{json,md}` + `_timing.csv` | Raw Kaggle results, fetched after the run (not included in this repo). |
| `experiment_ledger.md` | Write-up. **Not** a new `../exp1-15/scaling_curve.md` master-table row - different test set, so these numbers do not compare to Exp 8-15. |

## Decisions - all settled

| # | Decision | Answer |
|---|---|---|
| **D1** | val set | **Per-seed**, 10% of `P`'s stories, story-disjoint, drawn in the notebook from the same seed that drives sampling and training. Real and synthetic share the split at each seed, so the pairing stays clean, and a bad draw averages out across seeds instead of being locked in. Val is only 19-68 rows, which is why a single fixed draw was the wrong call. |
| **D2** | scale axis | Reuse **`make_scale_ids.py`** as in Exp 10-15: slice the 474 list to N first, then intersect. Keeps the scaling axis continuous with the existing curve. |
| **D3** | seeds | **5** (as Exp 15). |
| **D4** | `sample_one` tie-break | **None needed.** A/B/C produce no conflict whichever candidate is picked, so no candidate is preferable - uniform random seeded on `(seed, sid)`, which is what the spec says and what the synthetic side must do anyway. The only filter is `DUP_SKIP`. |

Also settled earlier: test label rule = **Max**; train label rule = dialogue-relative with the 5
dup candidates dropped; jitter / hard-negative reply = **not used** (question-only never needed it,
and `convert_data.py` is banned); real side rebuilt from scratch = forced by the ban.

Nothing is open. Built and verified; the only remaining step is pushing to Kaggle and running.

## Verification actually performed

| Check | Result |
|---|---|
| `DUP_SKIP` derived from the data, asserted against the 5 planned ids | pass |
| real vs synthetic `[CTX]` half byte-identical for all 312 stories | pass |
| test: 82 stories -> 217 entries -> 203 kept -> 488 rows -> 356 examples, 75 pos | pass |
| test: zero duplicate `(story, question text)` keys after Max | pass |
| pools: positives == dialogue count (367 == 367, 846 == 846) | pass |
| `\|P\|` per scale == 82/126/167/209/250/282/312 | pass |
| all 70 runs: train positives == train story count, val positives == val story count | pass |
| all 70 runs: no identical input carrying two labels | pass |
| notebook: 16 cells, every code cell compiles; data path + grid + aggregation dry-run | pass |
