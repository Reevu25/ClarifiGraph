# Data construction (Exp 16–20)

How the training, validation and test data for Exp 16–20 are built, matching the code in
`../code/build_data/` and the notebooks in `../code/notebooks/`. The task and labels are defined in
`task_and_metrics.md`. The full design record, with every decision and the measurements behind
it, is `matched_setup.md` (question only) and `fullctx_challenges.md` (full context).

Every count in the tables below is asserted by the builders or the notebooks when they run, so a
silent change in the data fails loudly.

## What produces what

```mermaid
flowchart TD
    HF["outputs/collapsed_datasets/<br/>outputs/stories/<br/>(from Hugging Face)"]
    TR["coqa_abg_train.json"]
    K["kept_ids.txt"]
    TE["coqa_abg_test.json"]
    TI["test_ids.txt"]

    PB["build_qonly_pools.py<br/>build_fullctx_pools.py"]
    TB["build_qonly_test.py<br/>build_fullctx_test.py"]
    TA["build_qonly_test_all.py<br/>build_fullctx_test_all.py"]

    P["training pools<br/>validation pools<br/>master_ids.txt"]
    TPA["pool-A test set<br/>(Exp 17 / 18)"]
    TALL["all-stories test set<br/>(Exp 19 / 20)"]

    NB["notebook, once per seed:<br/>validation split, one dialogue per story,<br/>training, evaluation"]

    HF --> PB
    TR --> PB
    K --> PB
    TE --> TB
    TI --> TB
    TE --> TA
    PB --> P
    TB --> TPA
    TA --> TALL
    P --> NB
    TPA -->|one test set| NB
    TALL -->|one test set| NB
```

The builders are deterministic and run once (output in `outputs/phase2/`). Everything that
depends on a seed happens inside the notebook, so changing seeds never needs new data.

## Sources

| File | What it holds | Role |
|---|---|---|
| `data/external/coqa_abg_train.json` | 6,468 Abg-CoQA entries. One entry = one target question with 1–2 earlier question-answer pairs, marked `ambiguous` or `non_ambiguous`. Entry id = `<story>\|<target turn>\|<number of earlier pairs>`. | Real training dialogues |
| `outputs/collapsed_datasets/` | Our pipeline's final output, as published on Hugging Face: 849 records over 314 stories. One record = one ambiguous relation: the earlier question-answer pairs, the ambiguous question, the clarification question, and one branch per option (reply, final answer). | Synthetic training dialogues |
| `outputs/stories/` | Story texts written by the pipeline. | Story text for synthetic rows |
| `data/external/coqa_abg_test.json` | 1,055 Abg-CoQA test entries over 500 stories, no overlap with the training stories. | Test dialogues |
| `data/dataset-prep/non-temporal_curation/kept_ids.txt` | 474 curated training-story ids, ambiguity not about time, in order. | Story pool and scale axis |
| `../code/build_data/test_ids.txt` | Temporal marks on the 107 test stories that have an ambiguous turn: 82 `no`, 25 `yes`. | Defines test pool A |

The `outputs/` folder is not in the repo. It is the pipeline's generated dataset, published on
Hugging Face (link: `docs/overview.md`, "The final dataset"). Download it into the repo root, so
that `outputs/collapsed_datasets/` and `outputs/stories/` exist, before running the pool builders.
The test builders need only the Abg-CoQA files.

## Terms

One Abg-CoQA entry (story `3mrnmeiqw56412sizp4x2hhph8pldd`, entry `…|13|2`):

```
earlier pair 1     USER  When was the town named?
                   ASST  25 May 1824
earlier pair 2     USER  Did they ever change the spelling?
                   ASST  Yes
target question    USER  What was it named after?                         (marked ambiguous)
clarification      ASST  Do you mean what was it named after by the land speculators who
                         founded it or what was it named after by the local Ojibwa?
                     │
                     ├── reply A   USER  I mean what was it named after by the founders.
                     │             ASST  It was named after their wives, both named Ann, and for
                     │                   the stands of Bur Oak.
                     │
                     └── reply B   USER  I mean what was it named after by the Ojibwa?
                                   ASST  They named it kaw-goosh-kaw-nick, after the sound of
                                         Allen's sawmill.
```

The conversation branches after the clarification question. Reply A and reply B are two
**parallel** replies: alternative answers the user could give at the same point, one per reading
of the question. Only one of them would happen in a real conversation; reply B does not come after
reply A.

- **Earlier question-answer pairs**: the user-question / assistant-answer pairs before the target
  question: 1–2 in Abg-CoQA, 0–2 in our synthetic dialogues. They are a short slice, not the whole conversation (`task_and_metrics.md`, "Two
  input modes"). Abg-CoQA stores them as `history_turns`; our pipeline as `prior_turns`. An
  **earlier question** is the user half of a pair.
- **Target question**: the question the entry is about, marked `ambiguous` or `non_ambiguous`. In
  synthetic data it is called the **ambiguous question** (every synthetic one is ambiguous).
- **Replies**: the user's answers to the clarification question, parallel as shown above. A
  synthetic record has the same shape, with one reply per branch. When replies become rows (test
  and validation only), each parallel reply is its own row, and in full context each row holds the
  conversation up to the clarification question, never the other reply:

  ```
  row 1, label 0:   … [USR] What was it named after? [ASST] Do you mean … ? [USR] I mean … by the founders.
  row 2, label 0:   … [USR] What was it named after? [ASST] Do you mean … ? [USR] I mean … by the Ojibwa?
  ```
- **Dialogue**: one real entry or one synthetic record, as shown above.
- **Row**: one user turn turned into one labelled model input: `[CTX] story` + `[USR] the turn`
  (+ the turns before it, in full context), with label 0 or 1. Only user turns become rows;
  assistant turns appear only as context in full-context inputs.
- **Example**: a test or validation row after duplicates are merged (see "Test data"). Test-set
  sizes are counted in examples.
- **Pool**: the rows of every candidate dialogue, before the notebook samples from it.

For training, this entry gives 3 rows: the two earlier questions (label 0) and the target question
(label 1). The clarification and the replies are not used ("Worked example" below).

## The story pool

For a scale N (stories attempted), the story pool **P** is every story that is:

1. among the first N ids of `kept_ids.txt`, and
2. has at least one synthetic record, and
3. has at least one real entry marked `ambiguous` (after removing 5 bad entries, below).

| Stories attempted (first N ids) | 100 | 150 | 200 | 250 | 300 | 350 | 400 |
|---|---|---|---|---|---|---|---|
| Stories used (in P) | 82 | 126 | 167 | 209 | 250 | 282 | 312 |

Synthetic dialogues were generated only for the first 400 curated stories, because of API cost, so
400 is the last scale. Of those 400, 314 have at least one synthetic record (the others produced no
synthetic dialogue), and 2 of these lose their only real ambiguous entry to `DUP_SKIP` (below),
leaving 312.

**The 5 removed entries (`DUP_SKIP`).** In five real entries, the target question repeats one of
the entry's own earlier questions word for word. Two of them:

```
entry 3ftf2t8wlri896r0rn6xpwffosj9we|6|2
earlier pair 1     USER  Where was it located?              → would be label 0
                   ASST  the west side of the river
earlier pair 2     USER  What was the other?
                   ASST  Danube and Pest
target question    USER  Where was it located?              → label 1
clarification      ASST  Do you mean Buda or Pest?

entry 3f1567xtnw53p9vefe7rx7xt10u9ql|12|1
earlier pair 1     USER  How many?                          → would be label 0
                   ASST  Five
target question    USER  How many?                          → label 1
clarification      ASST  How many what?
```

As question-only rows, `[CTX] story` + `[USR] Where was it located?` would appear twice in one
dialogue, once with label 0 and once with label 1. A model cannot learn from that, so these 5
entries are dropped (the other three ask "for what?", "Another?" and "And another?"). Training rows
are shared by both input modes, so they are dropped in full context too. This removes 2 stories
from P at scale 400.

## Training data

Each source offers, per story, a set of **candidate dialogues**:

| Source | One candidate dialogue = | Rows it gives |
|---|---|---|
| real | one Abg-CoQA `ambiguous` entry | each earlier question → 0, the target question → 1 |
| syn | one record (one ambiguous relation) | each earlier question → 0, the ambiguous question → 1 |

**Replies are not training rows.** A training dialogue stops at the ambiguous question. The
clarification question, the parallel replies (Abg-CoQA's `clr_ans`, the synthetic branches'
`reply`) and the final answers are not used for training. Replies enter validation and test only.

The builders write *every* candidate into a **pool**: 820 real rows (367 Abg-CoQA ambiguous
dialogues) and 2,197 synthetic rows (846 synthetic dialogues), over the 312 stories. A pool is not
a training set: the same question can appear in several candidates.

Per seed, the notebook then draws **exactly one candidate dialogue per story per source**, by a
seeded hash. So:

- both sources train on the same stories, one dialogue each;
- every sampled dialogue has exactly one positive, so **train positives = number of training
  stories** — asserted on every run;
- a sampled training set never holds the same input with two labels — asserted.

Synthetic dialogues are a little longer, so the sources are matched on dialogues, not rows: at
scale 400 (281 training stories), real gives 622–629 rows per seed and synthetic 709–731 (about
15% more).

## Validation data

Per seed, **10% of P's stories** are held out for validation — the same stories for both sources
— and never used for training in that seed. Validation rows are built with the **test's recipe**,
not the training recipe, so that validation looks like the test:

| | Training recipe | Test recipe (used for validation) |
|---|---|---|
| Real dialogues used | one sampled `ambiguous` entry per story | every entry of the story, `ambiguous` and `non_ambiguous` (`ambiguous` ones after the quality filter, see "Test data") |
| Synthetic dialogues used | one sampled record per story | every record of the story |
| Turns per dialogue | earlier questions + the ambiguous question | earlier questions + the target question + every reply |
| Duplicates | none in a sampled set | merged as in the test |

Synthetic replies are labelled 0, except a reply that leads to a further clarification question,
which is labelled 1 (7 rows in the whole corpus).

**This is not leakage.** Validation stories come from the Abg-CoQA *training* file and are never
trained on in that seed. What validation copies from the test is only how rows are made: take every
turn of every dialogue, including the replies after the clarification question, instead of
stopping at the ambiguous question as training does. No test row, label or statistic is used.

The builders write the rows of all 312 stories into **validation pools** once; the notebook keeps
only the held-out stories' rows for each seed:

| Validation pool (all 312 stories) | Question only | Full context |
|---|---|---|
| real | 1,949 rows, 13.5% positive | 2,470 rows, 11.3% positive |
| syn | 4,119 rows, 20.7% positive | 4,212 rows, 20.1% positive |

These pools are much larger than the training pools (820 / 2,197 rows) because they hold every
dialogue of every story, with all its turns, replies included, and real non-ambiguous entries
too, not one ambiguous dialogue cut at the ambiguous question. Each seed uses only its held-out
10%: at scale 400 (31 stories), 177–198 real and 348–443 synthetic rows in question only, 11–15%
and 19–22% positive, close to the test's 14.4%.

Validation picks the best checkpoint and the decision threshold (`training_method.md`); no test
statistic is ever used for either.

*Exp 16 differed here.* Its validation used the training recipe: for each held-out story, the one
sampled dialogue, cut at the ambiguous question. No replies, no non-ambiguous entries, so every 2–3
rows held one positive. At scale 400, seed 42, that was 69 real rows with 31 positive (45%), against
a 21% positive test, and the threshold tuned on it fired on almost everything. Exp 17 switched to
the test recipe; the current builders produce only that form.

## Test data

The model judges **user turns only**: is this user question (or reply) ambiguous? Assistant turns
are never rows. Two test sets, each in two input modes:

| | Pool A (Exp 17, 18) | All stories (Exp 19, 20) |
|---|---|---|
| Stories | the 82 marked `no` in `test_ids.txt` | all 500 in the test file |
| Entries | 217 → 203 after the quality filter | 1,055 → 1,037 |
| Raw rows | 658 = 285 earlier questions + 203 targets + 170 replies | 2,726 = 1,457 + 1,037 + 232 |
| Question only | 522 examples, 75 positive (14.4%) | 2,095 examples, 100 positive (4.8%) |
| Full context | 645 examples, 78 positive (12.1%) | 2,674 examples, 105 positive (3.9%) |

How a test set is made:

1. **Quality filter** (test and validation only, as in Exp 8–15). An `ambiguous` entry is dropped
   if:
   - its clarification has **fewer than 2 answer branches**: with a single reading there is
     nothing to choose between, so the question did not need a clarification and is not really
     ambiguous; or
   - **any answer is "Unknown"**: the assistant offered that reading in its own clarification
     question, so "Unknown" cannot be the right answer to it. The entry is faulty.
2. **One row per user turn** of every remaining entry, ambiguous and not:
   - earlier questions → 0 (assumed)
   - the target question → 1 if the entry is `ambiguous`, else 0 (annotated)
   - each reply to the clarification (`clarification_turn.answers[].clr_ans`) → 0 (assumed).
     Each parallel reply is its own row (see "Terms").
   - `clarification_turn_2` is left out: it is another wording of the same clarification, not a
     second step.
3. **Resolve duplicates.** Abg-CoQA entries of one story are overlapping slices of one
   conversation, so the same question appears in several entries:
   - as the target of one entry and an earlier question of another (`what did she draw?` in the
     worked example below), or
   - as the target of two entries with different numbers of earlier pairs, ambiguous with one and
     not with two (`Did he hold those titles in 2010?`, story `3b3wtrp3db2mxqttd3hq1pzqlxp92m`:
     ambiguous after "Who is CEO?" alone, not ambiguous once "Who is the current chairman?" also
     came before it).

   How they are resolved depends on the mode:
   - *Question only*: the earlier pairs are not in the input, so all copies become the same input.
     They are merged into one example per (story, question text), labelled 1 if any copy is
     labelled 1 ("Max"). The reasoning, given that question only shows the question with **no**
     earlier pairs:
     - **At least one copy is 1.** The question was ambiguous even with some earlier pairs in
       view. With no earlier pairs at all, it is surely ambiguous too, so the example is 1.
     - **All copies are 0.** Without its earlier pairs the question may well become ambiguous
       (a "What did he do then?" with no earlier pair to say who "he" is). We still keep 0 and do not relabel
       it ourselves: deciding when a question is ambiguous is exactly what the model is meant to
       learn, so the labels must stay the annotators', not ours.

     30 merged groups had opposite labels in pool A.
   - *Full context*: the earlier pairs are in the input, so most copies stay different inputs (only
     13 rows collide in pool A). Where they do collide, **the annotated label wins** over an
     assumed 0.

**Known label noise.** About 7 replies in pool A are themselves underspecified ("Yes, where?",
"Which insect?") and arguably mislabelled 0; 5 of them survive into the question-only test (1.0%).
They are documented, not removed: deciding which replies are ambiguous is exactly the judgement
under test.

## Worked example

### Training rows — one story, both sources

Story `3mrnmeiqw56412sizp4x2hhph8pldd` (Ann Arbor, in P), story text shortened:

> Ann Arbor was founded in 1824, named for wives of the village's founders and the stands of Bur
> Oak trees. … The local Ojibwa named the settlement kaw-goosh-kaw-nick, after the sound of Allen's
> sawmill.

Each source has one candidate dialogue for this story, so every seed that trains on this story
samples the same pair (on seeds where it is held out for validation, it is not trained on).

**Real** (Abg-CoQA entry `…|13|2`, shown in full under "Terms"), question only:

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

The record's two parallel replies ("I was asking about Ann Arbor." / "The Ojibwa name,
kaw-goosh-kaw-nick.") are not training rows.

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

Story `32xvdsjfpzx14acn2clv6b5aksj2ms` has three entries, all `ambiguous`:

| Entry | Earlier pairs (question → answer) | Target question | Clarification question | Replies |
|---|---|---|---|---|
| `…\|3\|1` | was she drawing? → Yes | what did she draw? | Do you mean in the Mystery section? | "Yes" / "No, I mean in the children's room." |
| `…\|5\|2` | what did she draw? → her mother; what did her mother find? → the book. | what color was it? | Do you mean the first book? | "Yes" / "No, I mean the second book." |
| `…\|10\|1` | who did she draw this time? → her best friend | did Angie sit in a blue chair? | Do you mean when she was drawing a picture of her best friend? | "Yes" / "No, I mean at any point." |

One row per user turn gives 4 + 5 + 4 = 13 raw rows. In question only, two groups merge, leaving
10 examples:

| Label | Input after `[CTX] story` | Where it comes from |
|---|---|---|
| 0 | `[USR] was she drawing?` | earlier question |
| 1 | `[USR] what did she draw?` | target of `…\|3\|1` (1) and earlier question of `…\|5\|2` (0): merged, Max = 1 |
| 0 | `[USR] Yes` | a reply in all three entries: merged |
| 0 | `[USR] No, I mean in the children's room.` | reply |
| 0 | `[USR] what did her mother find?` | earlier question |
| 1 | `[USR] what color was it?` | target |
| 0 | `[USR] No, I mean the second book.` | reply |
| 0 | `[USR] who did she draw this time?` | earlier question |
| 1 | `[USR] did Angie sit in a blue chair?` | target |
| 0 | `[USR] No, I mean at any point.` | reply |

In full context nothing merges, and all 13 rows stay: each "Yes" follows a different clarification
question, and "what did she draw?" has an earlier pair before it as a target but none as the first
question of `…|5|2`. One reply row in full context:

```
[CTX] story …
[USR] what did she draw?
[ASST] her mother
[USR] what did her mother find?
[ASST] the book.
[USR] what color was it?
[ASST] Do you mean the first book?
[USR] No, I mean the second book.
```

**Why a test story gives more rows than a training story.** Training takes one ambiguous dialogue
per story and stops at the ambiguous question: 2–3 rows. The test takes every entry, ambiguous and
not, and every reply: 10–13 rows from this one story. Validation is built the same way as the test.

Note what full context exposes: every reply row contains the clarification question, which only
ambiguous dialogues have. This, and turn depth, are the shortcuts discussed in
`fullctx_challenges.md`.

## Question only vs full context

Training rows are **the same occurrences** in both modes — same pools, same counts (820 / 2,197),
same sampling. Only the string the model reads changes:

| | Question only | Full context |
|---|---|---|
| Row field | `target_only_text` | `input_text` |
| Input | `[CTX] story` / `[USR] turn` | `[CTX] story` / the turns before it in its dialogue: the earlier question-answer pairs, up to 2 (for a reply, also the target question and the clarification question) / `[USR] turn` |
| Test and validation duplicates | merged, label = Max | kept apart; annotated label wins on collisions |

So any difference between Exp 17 and 18 (or 19 and 20) comes from the input representation alone.

## Who does what

| Step | Done by | Depends on the seed? |
|---|---|---|
| Story pool, `DUP_SKIP`, training pools, validation pools | `build_qonly_pools.py`, `build_fullctx_pools.py` | No |
| Pool-A test sets | `build_qonly_test.py`, `build_fullctx_test.py` | No |
| All-stories test sets | `build_qonly_test_all.py`, `build_fullctx_test_all.py` | No |
| Validation-story split, one-dialogue-per-story sampling, invariant checks | the notebook | **Yes** |

How to run the builders: `../README.md` → "Rebuilding the data".
