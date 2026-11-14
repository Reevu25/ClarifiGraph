# From one KG relation to what ModernBERT sees — a full worked example

> **Exp 1–15 record — does not match the code in this repo.** This follows the Exp 1–15 data recipe
> (`convert_data.py`, not included in this repo). The worked example for the current Exp 16–20
> builders is in `../docs/data_construction.md`.

This traces **one real relation of one real story** end-to-end: the raw record the KG
pipeline produced → the deterministic construction knobs → the exact training rows →
**the exact strings the two ModernBERT models read**. Every number and string below is the
real output of `convert_data.py` on this record (not illustrative).

- **Story:** `3z7vu45ipyhuewtayxbb9ure8sx1z6` (a CNN match report: AC Milan vs Arsenal)
- **Relation:** `WON` — the ambiguous question **"What was won?"** has two competing subjects in
  the story (**Alex-Oxlade Chamberlain** vs **AC Milan**). That two-subjects-one-relation shape is
  exactly the ambiguity the KG detects.

> Branches barely matter for training: the pipeline may find many candidate subjects, but the
> converter only ever uses **one** of them (for a single hard-negative). This relation has 2
> branches; the logic is identical with 2 or 20.

---

## The three constructions side by side

This doc traces the **synthetic** construction in full (Steps 0–6), then works a **real-train** and a
**test** example. Up front, here is how the three data paths differ:

| | Synthetic train (Steps 0–6) | **Real train** | Test |
|--|--|--|--|
| Source | KG `collapsed_datasets/` | `coqa_abg_train.json` | `coqa_abg_test.json` |
| Marked classes taken | **ambiguous only** — sourced purely from detected-ambiguous relations; label-0 rows are *constructed* (priors + 1 hard-negative), never a separately-marked non-ambiguous dialogue | **both** — human-marked **ambiguous *and* non-ambiguous** instances taken as-is | **both** — human-marked **ambiguous *and* non-ambiguous** instances taken as-is |
| Stories | the 79/127 pool | **same** 79/127 | 82 disjoint (leakage-free) |
| Row unit | 1 relation → ~3 rows | **1 annotated turn → 1 row** | 1 annotated turn → 1 row |
| History | synthesized | **real, verbatim** | real, verbatim |
| Jitter / hard-neg | **yes** | no | no |
| Quality filter | n/a | **none** (keeps degenerate) | drop `<2`-branch / Unknown |
| Label | pipeline-derived | **human mark** | human mark |
| Builder | `convert_data.py` | `build_abg_train.py` (`build_example`) | `build_abg_test_v2.py` (`build_example`) |

So **real-train and test are the same construction** (`build_example`), differing only in *which
stories* and *whether the quality filter runs*; **synthetic-train is the odd one out** — the only path
that *constructs* trajectories (jitter + hard-negative + per-user-turn expansion).

---

## Step 0 — The raw material (what the KG pipeline produced)

One record in `outputs/collapsed_datasets/collapsed_dataset_3z7vu45….json`:

```jsonc
{
  "story_id": "3z7vu45ipyhuewtayxbb9ure8sx1z6",
  "target_relation": "WON",
  "ambiguous_user_question": "What was won?",
  "clarification_question": "Do you mean what Alex-Oxlade Chamberlain won, or what AC Milan won?",
  "branches": [
    { "reply": "I was asking about Alex-Oxlade Chamberlain",   // branch 0
      "prior_turns": [ /* K=2 shared prior pairs, see below */ ] },
    { "reply": "I meant AC Milan" }                            // branch 1
  ]
}
```

The **prior turns** are shared by every branch (they are the unambiguous conversation *before*
the ambiguity). K = 2 pairs here:

| pair | speaker | text |
|--|--|--|
| 1 | user | What did Arsenal try to achieve after trailing 4-0 from the first leg? |
| 1 | assistant | Arsenal attempted a comeback. |
| 2 | user | What did Arsene Wenger think Robin van Persie was trying to do? |
| 2 | assistant | He thought Robin van Persie wanted to chip the goalkeeper. |

The **story text** (`outputs/stories/story_3z7vu45….txt`, 277 words) — this is the `[CTX]` block,
byte-identical in every example below:

> (CNN) -- AC Milan withstood a brave comeback from Arsenal to advance to the quarterfinals of the Champions League Tuesday despite a 3-0 defeat in the second leg at the Emirates. The Italian champions had led 4-0 from the first leg last month and few bar the most optimistic of Arsenal fans gave Arsene Wenger's men any hope of retrieving the deficit. But first-half goals from Laurent Koscielny, Tomas Rosicky and captain Robin van Persie gave the English Premier League side the perfect platform to complete a remarkable recovery. Koscielny headed home from a corner, Rosicky took advantage of a defensive mistake after a Theo Walcott run and van Persie slotted home a penalty after the excellent Alex-Oxlade Chamberlain was fouled. Milan were all at sea, but regrouped strongly after the break and blunted the Arsenal onslaught. Van Persie uncharacteristically fluffed the best chance for the home side to make it 4-4 on aggregate, but after fine work by Gervinho his effort was saved by Christian Abbiati. "I felt he wanted to chip the keeper because he was down but Abbiati got up very quickly but he reacted well and unfortunately we couldn't score, Wenger told Sky Sports. "I hoped in the final 10 or 15 minutes to create some more goal chances, but it didn't happen." At the other end, Zlatan Ibrahimovic came to life and twice came close to scoring the Milan goal which would have completely killed off the tie. But at the finish it was the Milan players who were celebrating, while Arsenal will be boosted in their challenge for a Champions League spot in the EPL and remain in the FA Cup.

---

## Step 1 — The three knobs (computed ONCE per relation)

The converter breaks a positional shortcut (pre-fix, the ambiguous turn was always the *deepest*,
so a turn-counter could cheat). It does this with seeded jitter. **The one thing to hold onto:**

> **`j`, `idx`, and `jr` are decided ONCE per relation** — seeded by `(SEED=42, story_id, relation)`,
> so every row this relation emits reuses the *same* three values. They are never re-rolled per row,
> and re-running the pipeline later gives the identical values.

For this relation the real values are:

| knob | formula | value | meaning |
|--|--|--|--|
| `k`  | `len(prior)//2` | **2** | number of prior pairs available |
| `j`  | `md5("42:jit:3z7v…:WON") % (k+1)` | **1** | keep the **1** most-recent prior pair before the ambiguity |
| `idx`| `md5("42:branch:3z7v…:WON") % 2` | **1** | use **branch 1** (the "AC Milan" branch) for the one hard-negative |
| `jr` | `md5("42:replyjit:3z7v…:WON") % k` | **0** | the hard-negative reply sits after **0** prior pairs |

In plain terms: **`j`** = how many prior pairs to keep before the ambiguous turn, **`idx`** = which
branch supplies the single hard-negative reply, **`jr`** = how deep that hard-negative sits. All three
are fixed for the whole relation, so they do not change from row to row below.

---

## Step 2 — Build the two trajectories (`relation_emissions`)

**Job 1 — the main path** (`mode = per_user_turn`): keep the `j = 1` most-recent prior pair, then
append the ambiguous question. Labels: prior user-Q → 0, ambiguous user-Q → 1, assistant → (context, no label).

```
[USR] What did Arsene Wenger think Robin van Persie was trying to do?   label 0
[ASST] He thought Robin van Persie wanted to chip the goalkeeper.       (context)
[USR] What was won?                                                     label 1
```
(Pair 1 was dropped because `j = 1`, keeping only the most-recent pair.)

**Job 2 — the hard-negative path** (`mode = last_only`): keep `jr = 0` prior pairs, then the
ambiguous question, then the clarification, then the resolving reply from `branch idx = 1`.

```
[USR] What was won?                                                             label 1
[ASST] Do you mean what Alex-Oxlade Chamberlain won, or what AC Milan won?      (context)
[USR] I meant AC Milan                                                          label 0
```
The reply is a genuine **unambiguous** turn (the clarification resolved it) — a *hard negative* that
sits as deep as the ambiguous turn, so the deepest turn in the data is not always positive.

**Why Job 2 uses `last_only` (and Job 1 uses `per_user_turn`):** `j` and `jr` are drawn
independently, so they can land on the same value. If the hard-negative path *also* emitted at every
user turn, its earlier truncations (the kept priors + the ambiguous question) would be **identical**
to rows Job 1 already produced whenever `jr == j` — duplicate rows. Emitting `last_only` keeps only
the final resolving reply, so nothing is duplicated; a global `input_text` de-dupe is the backstop.

---

## Step 3 — Emit rows (truncate the trajectory at each user turn)

A training row = the trajectory **cut off at a user turn** (so the turn being judged is always
last). `per_user_turn` emits at every user turn; `last_only` emits only at the final one.

| # | from | truncated at (last turn) | label | # `[ASST]` = depth |
|--|--|--|--|--|
| 1 | Job 1 | `[USR] What did Arsene Wenger think …?` | **0** | 0 |
| 2 | Job 1 | `[USR] What was won?` | **1** | 1 |
| 3 | Job 2 | `[USR] I meant AC Milan` | **0** | 1 |

**The de-confounding, visible in one relation:** depth 1 now holds **both** a positive (row 2) and a
negative (row 3); depth 0 holds a negative (row 1). No turn-count can separate the labels. That is
the entire purpose of `j`/`jr`.

So **one relation → 3 training rows (2 negative, 1 positive).**

---

## Step 4 — What each ModernBERT actually reads

Both models train on the **same 3 rows**; they differ only in **which text field** they read — this
is the whole point of the ablation (does dialogue history help?):

| model | reads field |
|--|--|
| **ModernBERT — full context** | `input_text` (story + all turns up to the target) |
| **ModernBERT — question-only** | `target_only_text` (story + the target turn only, history dropped) |

Below is the byte-exact string each model receives, per row. The `[CTX] …` block is always the
identical 277-word story from Step 0; to keep this readable it is abbreviated as
`[CTX] ⟨277-word story from Step 0⟩` in **every** row below (the real string is the full story each time).

### Row 1 — label 0 (a prior, unambiguous turn)
**full-context model sees:**
```
[CTX] ⟨277-word story from Step 0⟩
[USR] What did Arsene Wenger think Robin van Persie was trying to do?
```
**question-only model sees:**
```
[CTX] ⟨277-word story from Step 0⟩
[USR] What did Arsene Wenger think Robin van Persie was trying to do?
```
(Row 1 has no history, so the two views are identical here.)

### Row 2 — label 1 (the ambiguous question)
**full-context model sees:**
```
[CTX] ⟨277-word story from Step 0⟩
[USR] What did Arsene Wenger think Robin van Persie was trying to do?
[ASST] He thought Robin van Persie wanted to chip the goalkeeper.
[USR] What was won?
```
**question-only model sees** (history stripped — this is the ablation):
```
[CTX] ⟨277-word story from Step 0⟩
[USR] What was won?
```
The full-context model gets the `[ASST]` clue about van Persie; the question-only model must judge
"What was won?" from the story alone. (Empirically the question-only model does *better* — history
tends to distract on this task.)

### Row 3 — label 0 (the resolving reply — the hard negative)
**full-context model sees:**
```
[CTX] ⟨277-word story from Step 0⟩
[USR] What was won?
[ASST] Do you mean what Alex-Oxlade Chamberlain won, or what AC Milan won?
[USR] I meant AC Milan
```
**question-only model sees:**
```
[CTX] ⟨277-word story from Step 0⟩
[USR] I meant AC Milan
```
Note the same surface question "What was won?" is **label 1** in Row 2 but the follow-up reply
"I meant AC Milan" is **label 0** — the clarification resolved the ambiguity.

---

## Step 5 — What "sees" means at the token level (identical for both models)

The serialized string is what gets tokenized. Both ModernBERT variants:
1. Register `[CTX]`, `[USR]`, `[ASST]` as **special tokens** (one token id each — the tokenizer does
   not split them into sub-words).
2. Tokenize the string, **left-truncate** to `max_length` (1024 here — keeps the most recent turns,
   drops the *front* of the story if too long), wrap as `[CLS] … [SEP]`.
3. Feed the `[CLS]` representation to a linear head → 1 logit → sigmoid → **P(ambiguous)**; trained
   with class-weighted cross-entropy against the row's `label`.

Sketch for Row 1's token stream:
```
[CLS] [CTX] (CNN) -- AC Milan withstood … FA Cup. [USR] What did Arsene Wenger think … do? [SEP]
```
"Whichever model" only changes step 1–2's tokenizer and the context window (e.g. **ModernBERT-large**
or **NeoBERT** would read the *same* strings above, with their own tokenizer / max length). The
data contract does not change — that is why new models drop in without touching `convert_data.py`.

---

## Step 6 — Ledger for this one relation

| dialogue_id | turn_index | label | mode | full-context input | question-only input |
|--|--|--|--|--|--|
| `3z7v…::WON` | 0 | 0 | per_user_turn | story + prior-Q | story + prior-Q |
| `3z7v…::WON` | 1 | 1 | per_user_turn | story + prior-Q + ASST + **"What was won?"** | story + **"What was won?"** |
| `3z7v…::WON` | 1 | 0 | last_only | story + amb-Q + clarify + **"I meant AC Milan"** | story + **"I meant AC Milan"** |

79 such stories × ~2.7 relations each → the ~558 training rows the models actually fit on.

---

## The REAL-TRAINING side — a real worked example (the "real" arm of the comparison)

The **real-training** set (`build_abg_train.py`) is the *human* half of the synthetic-vs-real
comparison: train a ModernBERT on **real Abg-CoQA turns from the SAME stories** the synthetic pipeline
used, then score it on the same test. It uses the **exact same `build_example` as the test** — one row
per annotated turn, real `history_turns` as context, `target_turn.question` last, label = the human
`ambiguity` mark. Three things distinguish it:
- **Stories = the training stories** (the same 79/127 as synthetic), not the test stories.
- **No quality filter** (unlike the test): it *keeps* degenerate ambiguous entries (`<2` branches or
  `Unknown` answers) — real training data as-is.
- **Story-level train/val split** (seed 42), so val is story-disjoint from train.

Critically, it is built with **no jitter and no hard-negative** — so a real-training row looks *nothing*
like a synthetic-training row (which is *constructed*), and *exactly* like a test row (both are `build_example`).

**Exact size (both classes taken):** **224 rows across 79 stories** — train **201** (79 ambiguous /
122 non-ambiguous, 71 stories) + val **23** (9 / 14, 8 stories), story-disjoint (seed 42). Every row is
one annotated turn, and **only that turn's `target_turn` question is judged** (history is context).

### The real record — ambiguous (label 1)

Story `3w2lolrx…` (a USGS passage), turn `6` — a coreference ambiguity ("who is *they*?"):

```jsonc
{
  "id": "3w2lolrxlbfni6t5wqngs6le8llkre|6|2",
  "story": "The United States Geological Survey (USGS …) is a scientific agency of the US government …
            The USGS is a bureau of the United States Department of the Interior … ",   // full story below
  "history_turns": [
    {"question": "What is it?",                 "answer": "science for a changing world."},
    {"question": "What was said prior to this?","answer": "Earth Science in the Public Service."}
  ],
  "target_turn": {"question": "Are they involved in science?"},
  "ambiguity": "ambiguous",                     // -> label 1
  "clarification_turn": {
    "question": "Who do you mean by \"they\"?",
    "answers": [{"org_ans": "Yes"},             // "they" = the USGS scientists
                {"org_ans": "Technically, yes, since the USGS is part of the US Department of Interior."}]  // "they" = the Department
  }
}
```
"they" is unresolved — the USGS *scientists* vs the *Department of the Interior* — so the answer differs.
`build_example` → **one row, label 1** (byte-exact in `real_train.jsonl`, cross-checked). **Only the
`target_turn` "Are they involved in science?" is judged** — the two `[USR]/[ASST]` history pairs are
context and are never labelled. One annotated entry → exactly one row (no per-user-turn split).

The **USGS story** (`coqa_abg_train.json`, 231 words) — shown once here, referenced as
`[CTX] ⟨231-word USGS story from above⟩` below:

> The United States Geological Survey (USGS, formerly simply Geological Survey) is a scientific agency of the United States government. The scientists of the USGS study the landscape of the United States, its natural resources, and the natural hazards that threaten it. The organization has four major science disciplines, concerning biology, geography, geology, and hydrology. The USGS is a fact-finding research organization with no regulatory responsibility. The USGS is a bureau of the United States Department of the Interior; it is that department's sole scientific agency. The USGS employs approximately 8,670 people and is headquartered in Reston, Virginia. The USGS also has major offices near Lakewood, Colorado, at the Denver Federal Center, and Menlo Park, California. The current motto of the USGS, in use since August 1997, is "science for a changing world." The agency's previous slogan, adopted on the occasion of its hundredth anniversary, was "Earth Science in the Public Service." Prompted by a report from the National Academy of Sciences, the USGS was created, by a last-minute amendment, to an act of Congress on March 3, 1879. It was charged with the "classification of the public lands, and examination of the geological structure, mineral resources, and products of the national domain". This task was driven by the need to inventory the vast lands added to the United States by the Louisiana Purchase in 1803 and the Mexican-American War in 1848.

**Full-context model sees** (`input_text`):
```
[CTX] ⟨231-word USGS story from above⟩
[USR] What is it?
[ASST] science for a changing world.
[USR] What was said prior to this?
[ASST] Earth Science in the Public Service.
[USR] Are they involved in science?
```
**Question-only model sees:**
```
[CTX] ⟨231-word USGS story from above⟩
[USR] Are they involved in science?
```

### A non-ambiguous sibling (label 0)

Turn `4` of the same story — a real negative (its real `history_turns` are shown in full, so nothing
here is invented):
```jsonc
{ "id": "3w2lolrx…|4|1",
  "history_turns": [ {"question": "When was it started?", "answer": "August 1997"} ],
  "target_turn": {"question": "What is it?"},
  "ambiguity": "non_ambiguous" }                          // -> label 0
```
**Full-context model sees:**
```
[CTX] ⟨231-word USGS story from above⟩
[USR] When was it started?
[ASST] August 1997
[USR] What is it?
```
**Question-only model sees:** `[CTX] ⟨231-word USGS story from above⟩` then `[USR] What is it?`
(Again, only the `target_turn` "What is it?" is labelled; the one history pair is context.)

---

## The TEST side — a real worked example (the final leakage-free test)

The test set is **`build_abg_test_v2.py`** over **`coqa_abg_test.json`** (Abg-CoQA's held-out /
CoQA-dev split), restricted to the **82 human-verified non-temporal** ambiguity stories in
`test_ids.txt` (the ` : no` marks). It is **0-overlap with the 628 training pool** by
construction → leakage-free at every scale. Final size: **203 rows = 78 ambiguous / 125 non-ambiguous**,
drawn from **82 kept stories (78 of which actually yield rows)**. Of 92 raw ambiguous entries, 14 are
dropped by the quality filter; all 125 non-ambiguous are kept. This is the test used throughout scaling
and model-swapping.

**It is built differently from training** — that contrast is the point:
- **No jitter, no hard-negative synthesis, no per-user-turn expansion.** Each **annotated Abg-CoQA
  turn** → **exactly one row**; its real `history_turns` are the `[USR]/[ASST]` context and its
  `target_turn.question` is last. **Only that `target_turn` is judged** — the history turns are never
  assigned a label (there is no per-user-turn splitting; that is the synthetic path only).
- **Label = the human `ambiguity` mark** (`ambiguous → 1`, `non_ambiguous → 0`) — not pipeline-derived.
- Same `[CTX]/[USR]/[ASST]` serialization + left-truncation as training, so the model consumes test
  rows exactly like train rows. (This is the *same* `build_example` the real-training arm uses, so
  real-train rows look identical to test rows — real turns, both classes, no synthesis.)

### The real record — ambiguous (label 1)

Story `3wygz5xf…` (a Santa/reindeer passage), turn `4` (verbatim from `coqa_abg_test.json`):

```jsonc
{
  "id": "3wygz5xf3wfzjltibfnligqathgks1|4|2",
  "story": "Santa Claus makes sure … Santa also gives the reindeer candy to keep up their energy … Next,
            Santa has to make sure that the reindeer have a good meal before they go. Santa wants to make
            sure he doesn't have to share the cookies kids leave for him …",   // full text shown below
  "history_turns": [
    {"question": "What candy does he feed them most often?", "answer": "Candy canes."},
    {"question": "How many times has he been lost?",         "answer": "Once."}
  ],
  "target_turn": {"question": "Why does he make sure they are well fed?"},
  "ambiguity": "ambiguous",                        // -> label 1
  "clarification_turn": {
    "question": "Do you want to know why he feeds them candy or why he feeds them a good meal?",
    "answers": [{"org_ans": "to keep up their energy"},
                {"org_ans": "to make sure he doesn't have to share the cookies kids leave for him"}]
  }
}
```

Genuine ambiguity: *"well fed"* could mean the **candy** (to keep up energy) or the **good meal** (so
Santa keeps his cookies) — two distinct answers grounded in the story. `build_example` → **one row,
label 1** (byte-exact from `test_v2_abgtest.jsonl`, cross-checked). **Only the `target_turn` "Why does
he make sure they are well fed?" is judged**; the two history pairs are context, never labelled.

**Full-context model sees** (`input_text`):
```
[CTX] Santa Claus makes sure that every year at Christmas time that his reindeer are ready to deliver gifts to girls and boys all over the world. Without the reindeer, how would Santa fly from home to home? The most important thing that Santa has to do for the reindeer is to make sure they have their coffee on Christmas Eve. Without the coffee, they won't stay awake for very long. Sleeping reindeer are not very helpful. Santa also gives the reindeer candy to keep up their energy. In the North Pole, the main candy is candy canes in red and white. Reindeer love the candy canes that are different colors best and Santa says that helps them fly faster. Next, Santa has to make sure that the reindeer have a good meal before they go. Santa wants to make sure he doesn't have to share the cookies kids leave for him. The last thing Santa has to do is make sure the reindeer know where they are going. Santa has only been lost one time on Christmas Eve and he does not want that to happen again.
[USR] What candy does he feed them most often?
[ASST] Candy canes.
[USR] How many times has he been lost?
[ASST] Once.
[USR] Why does he make sure they are well fed?
```
**Question-only model sees** (`target_only_text` — history stripped):
```
[CTX] ⟨same Santa story as above⟩
[USR] Why does he make sure they are well fed?
```

### A non-ambiguous sibling from the same story (label 0)

Turn `10` of the same story — **this is where the test's negatives come from** (real, in-story turns;
its real `history_turns` shown in full so nothing is invented):

```jsonc
{ "id": "3wygz5xf…|10|2",
  "history_turns": [ {"question": "How necessary are the reindeer?", "answer": "Very. Without the reindeer, Santa would not be able to fly from home to home."},
                     {"question": "Where do they live?",            "answer": "North Pole."} ],
  "target_turn": {"question": "What does Santa eat?"},   // single referent -> unambiguous
  "ambiguity": "non_ambiguous" }                          // -> label 0
```
**Full-context model sees:**
```
[CTX] ⟨same Santa story as above⟩
[USR] How necessary are the reindeer?
[ASST] Very. Without the reindeer, Santa would not be able to fly from home to home.
[USR] Where do they live?
[ASST] North Pole.
[USR] What does Santa eat?
```
**Question-only model sees:**
```
[CTX] ⟨same Santa story as above⟩
[USR] What does Santa eat?
```

So the two classes both come **straight from the human annotation** on the same story — no jitter, no
hard-negative, **one row per annotated turn (only the `target_turn` judged)**. That is the whole test:
**203 rows (78 positive / 125 negative) across 82 leakage-free stories (78 of which yield rows)**,
scored identically to the training rows.
