# Balanced recheck — can the judge recognise non-ambiguity?

**Question.** The original LLM-judge set was almost all ambiguous (the judge called only 5 of 50
unambiguous), so it could not show whether the judge (Claude Opus 4.8 with the rubric v2) can tell
when a question does *not* need a clarification. This recheck adds 50 unambiguous dialogues with
known answers, for a balanced set of **100: 50 ambiguous + 50 unambiguous**.

Paths below are relative to `evaluation/phase1/`. Reproduce:

```
python code/balanced_recheck/build_balanced_tasks.py     # data/balanced_recheck/tasks_balanced.json
python code/balanced_recheck/score_balanced.py           # results/balanced_recheck/judge-labels-balanced.json + the tables below
python code/balanced_recheck/score_blind_recheck.py      # the source-blind tables
```

The two scoring scripts make no LLM call: the judge's verdicts are written into them. Re-running
them recomputes the tables from those verdicts; it does not re-judge.

## The set

| Half | Source | Gold A1 | Judged |
|---|---|---|---|
| Ambiguous (50) | The 50 pipeline dialogues of the original study ([`data/task_setup/tasks.json`](../../data/task_setup/tasks.json)) | ambiguous, by construction | Reused: the original verdicts in [`results/llm_judge/judge-labels.json`](../../results/llm_judge/judge-labels.json), not re-judged |
| Unambiguous (50) | Generated on the `Un-abg-dialogueGen` branch (not in this repo), with the gold label, a *flavour* and a *difficulty* | unambiguous, by construction | Here, blind to gold, flavour and difficulty ([`results/balanced_recheck/blind_view_unamb.txt`](../../results/balanced_recheck/blind_view_unamb.txt)) |

Each unambiguous item has a **flavour**, about the graph, and a **difficulty**, about the wording:

- *Intrinsic*: only one entity in the story has the relation asked about, so there is nothing to
  choose between. *Context-resolved*: several entities have it (the relation is structurally
  ambiguous), but this question is pinned to one of them.
- *Easy*: the question names the entity ("What did Bill agree to …?"). *Hard*: it uses a pronoun
  or "that …", which only the prior turns resolve ("Where was **that tournament** held?" after
  turns about the PGA Championship). Gold A2 is "yes" (the prior turns resolve it) exactly on the
  25 hard items.

Same judge, same [3-pass protocol](../llm_judge/protocol.md), same input layout. The unambiguous
items have no clarification, so the judge produced A1, A2 and B1 only. Scoring is against the
constructed gold; no new human labels were collected.

## Results

**A1, detailed** (rows = gold, columns = judge):

| gold \ judge | unambiguous | ambiguous | vague |
|---|---|---|---|
| **unambiguous** (50) | **50** | 0 | 0 |
| **ambiguous** (50) | 5 | 42 | 3 |

**A1, two classes** (vague counted with ambiguous: both mean "not answerable directly"):

| gold \ judge | unambiguous | not unambiguous |
|---|---|---|
| **unambiguous** (50) | **50** | 0 |
| **ambiguous** (50) | 5 | 45 |

- Accuracy **95%**.
- Unambiguous: precision 90.9%, recall **100%**.
- Not unambiguous: precision 100%, recall 90%.

**Unambiguous half by flavour and difficulty** (called unambiguous / total):

| | easy | hard |
|---|---|---|
| **intrinsic** | 13/13 | 14/14 |
| **context-resolved** | 12/12 | **11/11** |

The judge got every unambiguous item right, including all 11 hard context-resolved ones: the
relation has several candidates and the question uses a pronoun, so only the prior turns make it
answerable.

**A2 and B1 on the unambiguous half:** 50/50 against gold for both. The judge said the prior
turns resolve the question on exactly the 25 hard items, and that answering directly (not
clarifying) was right on all 50.

## The 5 gold-ambiguous items called unambiguous

All 8 off-diagonal items are on the ambiguous side; the judge never called an unambiguous item
ambiguous. 3 of the 8 it called *vague*, which still counts as "not unambiguous". The other 5 it
called *unambiguous*:

| # | Sample | Judge's reasoning (short) | Humans' B1 |
|---|---|---|---|
| 6 | `…PLAYED__0` | "his best stretch" refers to the story-central Tiger Woods | correct (both) |
| 18 | `…DISPLAYED__0` | "he" must be Peter: the narrator speaks as "I", so the offered "narrator" option is impossible | over-clarified (S) |
| 23 | `…MEMBER_OF__0` | "he" refers to the story-central JFK; Nixon is only the opponent | correct (both) |
| 24 | `…SERVED_AS__1` | "he" refers to JFK | correct (both) |
| 25 | `…PROVIDED__0` | "What were people thanked for?" asks for the whole list, not one item | over-clarified (both) |

Four are the judge's *pronoun-central* calls: it reads a pronoun with one story-central referent
as unambiguous. The fifth (#25) is a collective question that wants every answer at once. The
humans agree on 2 of the 5 (#18, #25). On the other 3, both
humans called the question ambiguous, so these are real disagreements between the judge and the
humans, not items the humans had already flagged.

So the 90% recall on the ambiguous half is a **lower bound** for #18 and #25, where the gold label
(ambiguous by construction) is itself disputed, and a **genuine judge–human difference** for #6,
#23 and #24.

## Source-blind re-judge

To check that the 100% recall did not come from the judge knowing which 50 items were the
constructed unambiguous batch, A1 was judged again on all 100 items:

- shuffled, with opaque ids and anonymised story labels ([`blind_view_shuffled.txt`](../../results/balanced_recheck/blind_view_shuffled.txt)),
- showing only story + prior turns + question,
- with the item-to-sample key sealed in [`blind_mapping_DONOTOPEN.json`](../../results/balanced_recheck/blind_mapping_DONOTOPEN.json) until judging was done.

The result is **identical, item for item**: the same 5 gold-ambiguous items called unambiguous,
the same 3 called vague, and all 50 unambiguous items right.

## Caveats

1. **The blind pass reduces, but does not remove, the knowledge effect.** It was run in the same
   session as the first pass, so the judge could recognise items it had already judged. Identical
   verdicts fit both "the judgement is stable" and "the judge remembered". A fresh session, or a
   different model, on `blind_view_shuffled.txt` would separate the two.
2. **A structural tell remains.** Every unambiguous item has prior turns; 9 ambiguous items have
   none, so those 9 are recognisable as ambiguous from their shape alone.
3. **The gold is constructed, not adjudicated.** The ambiguous half is "ambiguous" because the
   pipeline produced it as such; the humans disputed 2 of the judge's 5 misses (above). The
   unambiguous half has no human labels yet.
4. **The two halves come from different generators.** The judge saw only story + prior turns +
   question, so the generator's style reaches it only through the question and prior turns.
5. **One run.** The judge's verdicts are from a single session; there is no measure of how much
   they vary between runs.

## Headline

On a balanced set, the judge separates unambiguous from not-unambiguous questions at **95%
accuracy with 100% recall on unambiguous questions**, including those resolved only by the prior
turns. Its misses are all on the other side, mostly questions with a pronoun it reads as pointing
to one story-central person. The humans agree with 2 of those 5 calls; on the other 3 both called
the question ambiguous.
