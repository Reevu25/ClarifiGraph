# Full-context extension — challenges to settle before designing

> **Design record, written before Exp 18 and kept as written.** What was then decided, against the
> table at the end: training examples are **one per user turn**, each with its own growing prefix
> (Option B — decisions 1 and 4); the depth confound was **left in place**, since jitter was not
> allowed (decision 2); reply-to-clarification turns stay in validation and test (decision 3); the
> **position-only probe was reinstated** (decision 5). The outcome matched Challenge 2's warning:
> full-context models do not beat turn counting (`results.md`, Exp 18 and 20). The current method in
> plain form: `data_construction.md`.

**Status (at the time):** analysis only. No code, no plan, no decisions taken. This exists so the design
choices are made deliberately rather than discovered mid-build.

Goal: extend the Exp 16/17 matched real-vs-synthetic setup to **full context** — the input becomes
story + every prior turn + the user turn being judged, instead of story + that turn alone. Separate
pool files from the question-only ones. Reuse the rest of the machinery.

Every number below was measured on the live data.

---

## First, the good news: two problems disappear

**1. Max collapsing is not needed, and you were right that it shouldn't be applied.** In
question-only, one story's entries are history-length slices of one dialogue, so the same question
text recurs with contradictory labels — 136 duplicate rows and 30 label conflicts in the test set.
With full context, the history is *in the input*, so `|8|1` (1 prior turn) and `|8|2` (2 prior
turns) are different strings:

| Test set built per entry | examples | duplicate inputs | label conflicts |
|---|---|---|---|
| question-only (Exp 17) | 522 | 136 collapsed | 30 |
| **full context** | **203** | **0** | **0** |

The label genuinely depends on how much history was shown, and full context can represent that.
Cause B from the Exp 16/17 analysis stops being a conflict and becomes two honest examples.

**2. It restores comparability with Exp 8–15.** A per-entry full-context test over pool A is
**203 examples / 78 positive / 38.4%** — the exact shape of the test set Exp 8–15 used. Eight
earlier experiments would become directly comparable again, which neither Exp 16 (356) nor Exp 17
(522) is.

**3. Token length is a non-issue.** Median 279 words vs question-only's 268, max 400 vs 381.
`MAX_LENGTH` does not need to change.

---

## Challenge 1 — the matched design breaks outright. This is the blocker.

Training samples **one ambiguous dialogue per story**. Under full context with one example per
entry, that dialogue yields exactly **one** example — its target turn — and that target is
ambiguous by selection.

| Option A: one example per entry | examples @ scale 400 | positive |
|---|---|---|
| real | 312 | **312 (100%)** |
| synthetic | 312 | **312 (100%)** |

**There are no negatives at all.** In question-only the prior turns supplied them; here they are
folded into the input instead of becoming their own examples. The training set is degenerate and
nothing can be learned from it.

So full context forces a change to *where negatives come from*, and that is a change to the matched
design itself — not a detail.

### Option B — one example per user turn, each with its own prefix

| | examples @ 400 | positive |
|---|---|---|
| real | 709 | 44% |
| synthetic | 779 | 40% |

Numerically fine, and identical counts to Exp 17. But the prefix for a *history* turn corresponds
to no annotated entry: Abg-CoQA history length is only ever **1 or 2, never 0**, so
`[CTX] story [USR] q6` never exists as an annotation. We would be constructing inputs and assuming
their label. That is the same assumption question-only already makes (58% of its test rows are
unannotated history turns), but here it also drags in Challenge 2.

### Option C — also sample a non-ambiguous entry per story

| | examples @ 400 | positive |
|---|---|---|
| real | ~556 | ~56% |
| synthetic | — | — |

**Fails on asymmetry.** All 851 synthetic records are ambiguous relations by construction; there is
no such thing as a non-ambiguous synthetic entry. Real would draw negatives from a source synthetic
cannot match, which destroys the matched comparison. Real has 525 non-ambiguous entries available
across `P`; synthetic has 0.

---

## Challenge 2 — the depth confound returns, and it is worse than it was in Exp 6

This is what killed the V2 recipe: Exp 6 found naive full context scored **0.309 PR-AUC, below the
0.338 position-only probe** — the model learned less than counting turns. Jitter (V1) existed
solely to break it, and `convert_data.py` is banned.

**Synthetic, one example per user turn, no jitter:**

| user turn # | n | label 1 | label 0 | % positive |
|---|---|---|---|---|
| 1 | 851 | 170 | 681 | 20% |
| 2 | 681 | 3 | 678 | 0% |
| **3** | **678** | **678** | **0** | **100%** |

Turn 3 is **678/678 positive**. Counting user turns classifies the training set perfectly. Adding
branch replies barely helps — turn 3 becomes 97%, turn 4 is 0%.

**And the real test points the opposite way:**

| | real test | real train |
|---|---|---|
| 1 prior turn | **50%** ambiguous | 49% |
| 2 prior turns | **22%** ambiguous | 28% |

Synthetic says *deeper ⇒ ambiguous* (100% at turn 3). Real says *deeper ⇒ less ambiguous*. A model
that learns the synthetic depth shortcut is not merely unhelped on the real test — it is
**anti-correlated** with the truth. This is worse than the Exp 6 situation, which was measured
before scale and before the matched design.

The position-only probe, which was degenerate under question-only (every row has exactly one
`[USR]`, zero `[ASST]`), becomes meaningful again and **must** be reinstated as the leakage ceiling.

---

## Challenge 3 — clarification turns are a perfect leak marker

| | has a clarification turn |
|---|---|
| ambiguous entries | **78 / 78** |
| non-ambiguous entries | **0 / 125** |

A clarification turn exists **only** in ambiguous entries. So any context containing
`[ASST] Do you mean X or Y?` marks the dialogue as ambiguous with certainty.

This matters the moment `clr_ans` turns are included as examples (as Exp 17 does): a `clr_ans`
example's full context necessarily contains the clarification question, and every such example is
label 0. The model gets a perfectly separating feature — clarification present ⇒ 0 — that has
nothing to do with detecting ambiguity.

Question-only was immune: it strips everything but the judged turn.

---

## Challenge 4 — "full context" is only 1–2 turns, not the dialogue

Abg-CoQA entries carry `history_turns` of length 1 or 2, never the full conversation from turn 1.
So "full context" here means *story + up to two prior Q/A pairs*, which is what Exp 8–15's
full-context arm actually used. Worth naming explicitly so the write-up does not overclaim, and so
nobody later expects the synthetic side's deeper dialogues to be comparable on context length.

Synthetic prior turns are also 0 or 2 user turns — 678 records have 2, 170 have 0, 3 have 1.

---

## Decisions that have to be made, in order

| # | Decision | Why it is blocking |
|---|---|---|
| **1** | Where do training negatives come from? | Option A is degenerate (100% positive). B fabricates prefixes; C breaks source symmetry. Nothing else is on the table yet. |
| **2** | What is done about the depth confound? | Left alone, turn count separates synthetic training perfectly and points the wrong way for real. Jitter is banned; V3 matched-depth only tied V1 in Exp 7. |
| **3** | Are clarification turns allowed in the context? | If yes, they perfectly mark ambiguous dialogues. If no, `clr_ans` examples cannot be included at all. |
| **4** | One example per entry, or per user turn? | Decides test size (203 vs ~500), whether Exp 8–15 comparability is regained, and whether prefixes are fabricated. |
| **5** | Is the position-only probe reinstated as a baseline? | It is the only way to show the model beats turn-counting. Degenerate in question-only, essential here. |

Decisions 1, 2 and 4 are coupled: choosing per-user-turn examples (4) supplies the negatives (1)
but creates the depth confound (2).

---

## What is NOT a problem

- Max collapsing — not needed, no duplicates, no conflicts.
- Token length — essentially unchanged.
- The test-set label noise from `clr_ans` — only arises if decision 3 admits them.
- Reuse of scales, seeds, `P`, model, loss, checkpointing, val construction — all transfer
  unchanged.
