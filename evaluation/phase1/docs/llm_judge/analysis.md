# LLM judge — results and analysis

**Claude Opus 4.8**, used as a third annotator on the 50 dialogues in
[`data/task_setup/tasks.json`](../../data/task_setup/tasks.json), following
[`protocol.md`](protocol.md). It judged five criteria: **A1** (query type), **A2** (prior turns
resolve it), **B1** (right action), **C1a** (clarification aims at the real ambiguity) and **C3**
(no answer leakage). It did not judge C1b, C2, C4, D1–D3, E1a or E1b. It saw only the samples and
the rubric, never the human labels (one exception, in [caveat 1](#caveats)).

Paths below are relative to `evaluation/phase1/`. Reproduce:

```
python code/llm_judge/build_judge_labels.py        # -> results/llm_judge/judge-labels.json
python code/human_annotation/agreement.py results/llm_judge/judge-labels.json data/human_annotation/subham-labels.json results/llm_judge/agreement_judge_vs_subham.csv
python code/human_annotation/agreement.py results/llm_judge/judge-labels.json data/human_annotation/reevu-labels.json results/llm_judge/agreement_judge_vs_reevu.csv
python code/llm_judge/compare_three.py              # -> results/llm_judge/comparison_three.html
```

`build_judge_labels.py` makes no LLM call: the judge's verdicts and rationales are written into
it. These commands rebuild the label file, tables and viewer from those verdicts; they do not
re-judge.

## Agreement with the two annotators

Raw agreement / Cohen's κ, n = 50. The **subham vs reevu** column is the human–human level, the
ceiling a judge can be expected to reach (details:
[`../human_annotation/Results.md`](../human_annotation/Results.md)).

| Criterion | subham vs reevu (ceiling) | judge vs subham | judge vs reevu |
|---|---|---|---|
| **A1** query type | 70% / 0.33 | 74% / **0.27** | 66% / 0.13 |
| **A2** prior turns resolve it | 94% / −0.03 | 98% / 0.00 | 96% / 0.00 |
| B1 right action | 70% / 0.16 | 76% / 0.13 | 72% / 0.01 |
| C1a aim | 72% / 0.20 | 72% / 0.17 | 70% / 0.03 |
| **C3** no answer leakage | 80% / 0.55 | 94% / **0.85** | 80% / 0.54 |

The judge agrees with at least one annotator on: A1 41/50, A2 50/50, B1 44/50, C1a 42/50,
C3 48/50.

**The judge's own labels:**

| Criterion | Judge | reevu | subham |
|---|---|---|---|
| A1 | 42 ambiguous, 5 unambiguous, 3 vague | 35 / 6 / 9 | 37 / 11 / 2 |
| A2 | 50 no | 48 no, 2 yes | 49 no, 1 yes |
| B1 | 45 correct, 5 over-clarified | 39 correct, 8 over-clarified, 3 under-clarified | 39 correct, 11 over-clarified |
| C3 | 37 no leak, 13 leak | 33 no leak, 14 leak, 3 NA | 36 no leak, 14 leak |

## Reading the results

- **C3 (answer leakage) is the strongest.** The judge matches subham at κ = 0.85, above the
  human–human level, and reevu at 0.54, about equal to it. C3 is the most objective criterion (does
  an option's text contain its branch's answer?), and the judge applies it consistently. It is the
  criterion to trust first if the judge is used at scale.
- **A1 (query type) is within the human range.** κ = 0.27 against subham (human level 0.33) and
  0.13 against reevu. The judge tracks subham more closely partly because their label mixes are
  closer: reevu used "vague" 9 times, subham 2, the judge 3.
- **A2 carries no signal.** Nearly every label from everyone is "no", so agreement is high and κ
  is zero. It confirms that the prior turns rarely give the answer away; it does not test whether
  the judge could spot it when they do.
- **B1 and C1a disagreements mostly come from A1.** All 6 dialogues where the judge's B1 differs
  from both annotators also have A1 differing from both, and so do 7 of the 8 C1a cases (#44 is
  the exception). B1 follows from A1, and C1a is NA whenever B1 is over-clarified, so one
  disagreement about query type shows up up to three times.

## Where the judge disagrees with both annotators

These are the contested cases; open them in
[`results/llm_judge/comparison_three.html`](../../results/llm_judge/comparison_three.html).

**A1 (9 dialogues)**, all on the unambiguous / ambiguous / vague boundary:

- *The judge reads a pronoun as pointing to the story's central person*: PLAYED (#6), MEMBER_OF
  (#23), SERVED_AS (#24). The judge said **unambiguous** ("his"/"he" → Tiger Woods, JFK); both
  annotators said ambiguous. The rubric's example #12 supports the judge's reading.
- *The annotators disagree with each other, and the judge picks a third value*: LOCATED_IN (#0),
  USED (#5), DERIVED_FROM (#14). One annotator said unambiguous, the other vague; the judge said
  **ambiguous**.
- *The judge doubts the ambiguity*: OWNED (#26), judge **vague**, both annotators ambiguous.
  MEMBER_OF (#32) and REFERRED_TO_AS (#46), judge **ambiguous**, both annotators unambiguous.

**C3 (2 dialogues)**, both where the judge is more lenient: EARNED (#30) and MEMBER_OF (#32). The
judge found no leak (the options name people, not the figures that are the answers); both
annotators saw one. Worth a spot-check.

**B1 (6) and C1a (8):** almost all follow from the A1 cases above.

## Was the judge swayed by the pipeline's options?

The protocol commits a **blind** A1 draft (story, prior turns and question only), then shows the
clarification for critique, then finalises, noting any change from the draft. No rationale
records such a change, and 23 of the 50 notes say explicitly that the draft was held. So, as far
as the record shows, seeing the pipeline's options did not change the judge's mind on query type.
Several critiques call the options spurious or leaking, e.g. #18, where the options offer "the
narrator" as a referent for "he" although the narrator speaks as "I". The record is the judge's
own notes, though, not a stored copy of each draft, so this is weaker evidence than a separate
blind pass.

## Caveats

1. **Small prior exposure.** During an earlier fix to the C1a/C1b gate, the judge's session saw
   the annotators' B1 and C1a values on the ~16 dialogues they marked over-clarified. A1, A2 and C3
   are unaffected, and the judge's over-clarified set (5 dialogues) shares only 2 with those 16, so
   it did not copy them.
2. **Compare to the human level, not to 1.0.** Human–human κ is 0.33 on A1 and 0.55 on C3, and near
   zero on the others; no judge can be expected to exceed that consistently.
3. **A2 is skewed** (see above); its value here is the recorded reasoning, not the score.
4. **One run.** The verdicts are from a single session. Running the protocol again, ideally in a
   fresh session or with a second model, would measure how stable they are.
5. **C1a has few usable labels.** It is NA wherever B1 is over-clarified, so fewer dialogues count
   and its κ is noisy. Read it together with A1 and B1.

Can the judge also recognise questions that are *not* ambiguous? This set is almost all ambiguous,
so it cannot tell; the [balanced recheck](../balanced_recheck/analysis.md) adds 50 unambiguous
dialogues to test that.
