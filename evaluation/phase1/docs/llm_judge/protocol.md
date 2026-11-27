# LLM-as-Judge Protocol — Clarification-Dialogue Rubric v2

Judge: **Claude Opus 4.8**, acting through Claude Code. Scope: **A1, A2, C1a, C3**, plus **B1**
(it decides whether C1a applies, and is scored like the others). The judge reasons **only** from `tasks.json` + this rubric —
it never consults the human label files, and it does **not** adopt the pipeline's own
clarification menu just because it exists. It behaves like an independent expert.

**How it was run.** The judge applied this protocol interactively, in one Claude Code session,
to the 50 samples in [`data/task_setup/tasks.json`](../../data/task_setup/tasks.json). Its verdicts and
rationales were then written into [`code/llm_judge/build_judge_labels.py`](../../code/llm_judge/build_judge_labels.py),
which turns them into `judge-labels.json`; no script calls an LLM. **To re-run the judge**, give a
model this file, the rubric and `tasks.json`, have it produce the output schema below, and replace
the verdicts in `build_judge_labels.py`. The [balanced recheck](../balanced_recheck/analysis.md)
used the same protocol on 50 more, unambiguous dialogues.

The criterion definitions below are summarised from `rubric.docx` (the full definitions, with
examples, are there); the allowed values are those of `label_config.xml`:

| Crit | Values | Question |
|---|---|---|
| a1 | unambiguous / ambiguous / vague | Type of the initial query |
| a2 | yes / no | Do the prior turns already resolve it? |
| b1 | correct / over-clarified / under-clarified | Right action (clarify vs answer)? — *gate only* |
| c1a | yes / no / NA | Aim: does the clarification target the genuine ambiguity? |
| c3 | yes / no / NA | No answer-leakage: does an option avoid spelling out a branch final? |

---

## Criterion rules (from the rubric)

**a1 — type of the initial query.** Decide with the *"can you build the list?"* test:
- `unambiguous` — one defensible reading in context; answerable directly.
- `ambiguous` — several distinct interpretations you can **list**; resolved by picking.
- `vague` — underspecified but **not** cleanly listable; resolved by narrowing.

Pronoun principles that decide many calls:
- Plural collective "they/them" ⇒ asks for the whole set as a list ⇒ **unambiguous** (forcing
  "X or Y?" is over-clarification, not a real fork).
- A pronoun points at the **story-central** entity; a figure merely mentioned is *not*
  automatically a second interpretation.
- "It/that" takes the nearest purpose-fitting entity already under discussion.

**a2 — do priors resolve it.** `yes` = priors pin the referent so the query is answerable
without clarifying. `no` = they don't — **and no priors ⇒ `no`.** Never NA.

**b1 (gate).** `over-clarified` = the query was answerable (a1 = unambiguous **or** a2 = yes) yet
it still clarified. Otherwise `correct` (an ambiguous/vague query that clarified). In this
dataset the pipeline always clarifies, so `under-clarified` does not occur. Incomplete options do
**not** make it under-clarified (that is coverage, out of scope here).

**c1a — aim.** `yes` = points at the real source of confusion. `no` = resolves a
different/invented ambiguity, or forces a vague question into a fake binary, or **misses the
genuinely distinct reading**. `NA` if there is no clarification **or** b1 = over-clarified.

**c3 — answer-leakage.** `yes` = no option spells out a branch's final answer. `no` = an option
states the answer outright (e.g. an option phrased as "Ryan Fitzgerald's video" when that *is*
the branch's final). `NA` only if there is no clarification. Leakage is independent of aim — a
well-aimed clarification can still leak.

---

## Per-sample procedure (3 passes)

Run these in order for every sample. The staged reveal keeps a1 honest: the blind draft is
committed **before** the pipeline's menu is seen, then critiqued, then finalized without bias.

### Pass 1 — Blind setup read
Look at **story + priors + query only**. Ignore clarification and branches.
1. **Draft a1** — enumerate the distinct candidate readings you can list from the story, apply
   the pronoun principles, classify unambiguous / ambiguous / vague. Record the draft + the list.
2. **a2** — do the priors pin the referent? yes / no (no priors ⇒ no).

### Pass 2 — Reveal & critique
Now reveal **clarification + branches**.
3. **Critique a1 against the menu** (→ `notes`): do the menu's options match the list you built?
   Is it a genuine list of competing referents or an invented/fake binary? Did it surface a
   legitimate reading you missed, or is it spurious? Critique against the rubric — do not adopt.
4. **b1** (gate) — over-clarified iff answerable-yet-clarified; else correct.
5. **c1a** — aim: does the clarification target the genuine ambiguity? `NA` if b1 = over-clarified.
6. **c3** — leakage: does any option spell out a branch's `final_answer`?

### Pass 3 — Debiased final
7. **a1 final** — hold the blind draft unless Pass-2 critique found a *legitimate* missed reading
   (revise) or exposed the menu as spurious (hold/adjust). Never flip merely to agree with the
   pipeline. If final ≠ draft, state why in `notes`.
8. Finalize a2, c1a, c3. Every criterion ends with a **verdict + one-line rationale**; `notes`
   holds the a1 critique and any draft→final change.

---

## Output schema (`judge-labels.json`)

Label-Studio format so the existing `agreement.py` / `compare_two.py` join on
`data.sample_id` unchanged. One item per sample:

```json
{ "data": { "sample_id": "…", "story_id": "…", "relation": "…",
            "story": "…", "priors": "…", "query": "…", "clarification": "…", "branches": "…" },
  "annotations": [ { "result": [
    {"from_name":"a1",       "to_name":"query",        "type":"choices",  "value":{"choices":["ambiguous"]}},
    {"from_name":"a1_reason","to_name":"query",        "type":"textarea", "value":{"text":["…"]}},
    {"from_name":"a2",       "to_name":"query",        "type":"choices",  "value":{"choices":["no"]}},
    {"from_name":"a2_reason","to_name":"query",        "type":"textarea", "value":{"text":["…"]}},
    {"from_name":"b1",       "to_name":"query",        "type":"choices",  "value":{"choices":["correct"]}},
    {"from_name":"c1a",      "to_name":"clarification", "type":"choices",  "value":{"choices":["yes"]}},
    {"from_name":"c1a_reason","to_name":"clarification","type":"textarea", "value":{"text":["…"]}},
    {"from_name":"c3",       "to_name":"clarification", "type":"choices",  "value":{"choices":["yes"]}},
    {"from_name":"c3_reason","to_name":"clarification","type":"textarea", "value":{"text":["…"]}},
    {"from_name":"notes",    "to_name":"query",         "type":"textarea", "value":{"text":["a1 critique + debias"]}}
  ] } ] }
```

`agreement.py` reads only `from_name in {a1,a2,b1,c1a,c1b,c2,c3,c4,d1,d2,d3,e1a,e1b}` and `notes`;
the `*_reason` entries are ignored by it and rendered by `compare_three.py`.

## Invariants (checked in verification)
- Exactly 50 items; every `sample_id` matches one in `tasks.json`.
- a1 ∈ {unambiguous, ambiguous, vague}; a2 ∈ {yes, no}; c1a, c3 ∈ {yes, no, NA}; b1 ∈ {correct,
  over-clarified, under-clarified}.
- **c1a = NA wherever b1 = over-clarified** (the gate).
- c3 = NA only when no clarification is present (all 50 have one, so c3 ≠ NA in practice).
