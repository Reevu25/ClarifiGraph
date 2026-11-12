# Human annotation — results

What the two annotators' labels say about the generated dialogues, and how far the two agree.
The numbers come from the files in [`results/human_annotation/`](../../results/human_annotation);
how to regenerate them is in [`README.md`](README.md). Paths below are relative to
`evaluation/phase1/`.

## What was labelled

- **50 dialogues** from the pipeline's final dataset, covering **23 stories** and **43 relations**
  ([`data/task_setup/tasks.json`](../../data/task_setup/tasks.json)). 41 of the 50 have prior turns.
- **Two annotators**, reevu (R) and subham (S), each labelled all 50 independently in Label Studio,
  on the 13-criterion rubric v2. Criteria and their values:
  [labeller guide §6](../task_setup/README.md#6-quick-reference--criteria-and-the-key-gates);
  full definitions: [`rubric.docx`](../../data/task_setup/rubric.docx).
- The raw exports are [`data/human_annotation/reevu-labels.json`](../../data/human_annotation/reevu-labels.json)
  and [`subham-labels.json`](../../data/human_annotation/subham-labels.json). S wrote a free-text
  note on 18 dialogues; R wrote none.

## The result files

| File | What it holds |
|---|---|
| [`agreement_reevu_vs_subham.csv`](../../results/human_annotation/agreement_reevu_vs_subham.csv) | One row per criterion: `n` (dialogues both labelled), `raw_agreement` (share where both picked the same value), `cohens_kappa` (agreement corrected for chance; NA counts as a value), `note`. |
| [`comparison_two.html`](../../results/human_annotation/comparison_two.html) | Open in a browser. A summary table, then one card per dialogue showing the query and both annotators' values side by side, with disagreements highlighted. |

## How good the dialogues are, per the annotators

Share of the 50 dialogues each annotator gave the passing value:

| Criterion | Passing value | R | S |
|---|---|---|---|
| E1a final answers faithful to the story | yes | 98% | 100% |
| E1b no hallucination anywhere | none | 98% | 100% |
| D1 final answer matches the chosen option | all-match | 92% | 100% |
| C2 clarification options are distinct | yes | 90% | 96% |
| D2 branch answers genuinely differ | yes | 88% | 96% |
| D3 each final answer complete | adequate | 84% | 92% |
| B1 clarifying was the right action | correct | 78% | 78% |
| C1a clarification aims at the real ambiguity | yes | 80% | 76% |
| C1b options cover the real readings | yes | 66% | 60% |
| C3 clarification gives no answer away | yes | 66% | 72% |

The rest of each row is "no" (or the failing value) plus NA. C1a and C1b are NA whenever B1 is
over-clarified: that is nearly all of C1a's non-passing share and about half of C1b's.

**Reading it.**

- **Answers are grounded and correct.** Faithfulness, no hallucination, matching and completeness
  are all at 84–100% for both annotators.
- **The weak spots are before the answers.** About one dialogue in five asks for clarification
  when one reading was clearly meant (B1), about a third of the option lists miss or add a reading
  (C1b), and 28–34% of clarifications hint at an answer (C3).
- **Answer leakage is the clearest finding.** 19 of the 50 dialogues were flagged as leaking by
  at least one annotator, 9 by both. The current pipeline's clarification prompt now requires the
  option names and nothing else.

## How far the annotators agree

From `agreement_reevu_vs_subham.csv` (n = 50 for every criterion):

| Criterion | Raw agreement | Cohen's κ |
|---|---|---|
| A1 query type | 70% | 0.33 |
| A2 prior turns resolve it | 94% | −0.03 |
| B1 right action | 70% | 0.16 |
| C1a aim | 72% | 0.20 |
| C1b coverage | 56% | 0.18 |
| C2 distinct options | 90% | 0.26 |
| C3 no answer leakage | 80% | **0.55** |
| C4 multi-hop coherence | 98% | 0.00 |
| D1 match | 92% | 0.00 |
| D2 distinct outcomes | 84% | −0.05 |
| D3 completeness | 76% | −0.09 |
| E1a faithful | 98% | 0.00 |
| E1b hallucination | 98% | 0.00 |

**Reading it.**

- **High raw agreement with κ near zero is not a contradiction.** On A2, C4, D1, E1a and E1b
  almost every label is the same value (e.g. 49 of 50 "no hallucination"). Chance agreement is then
  already near 100%, so κ has nothing left to measure. Read the raw percentage for these.
- **C3 (answer leakage) is the most reliable criterion**: κ = 0.55, moderate agreement. It is also
  the most objective one: does an option's text contain its branch's answer?
- **The judgement-heavy criteria agree poorly**: A1 (0.33), B1 (0.16), C1a (0.20), C1b (0.18).
  Deciding whether a question is ambiguous, unambiguous or vague is hard to do consistently, and
  B1, C1a and C1b depend on that decision.

**Where they disagree on query type (A1).** Of the 15 dialogues they labelled differently:

| R \ S | ambiguous | unambiguous | vague |
|---|---|---|---|
| **ambiguous** | 30 | 5 | 0 |
| **unambiguous** | 3 | 3 | 0 |
| **vague** | 4 | 3 | 2 |

R uses "vague" much more often (9 times vs S's 2). S calls a question unambiguous more often
(11 vs 6), so S also marks more dialogues over-clarified on B1 (11 vs 8). Only 3 dialogues were
marked over-clarified by both: the two annotators largely disagree on *which* dialogues did not
need a clarification.

**Rubric deviations to reconcile.** R marked 3 dialogues (#27, #29, #32) B1 = under-clarified and
used NA for C3 on 3 dialogues (#25, #32, #46). Every dialogue has a clarification, so the rubric
allows neither (under-clarified means the system answered without clarifying; C3 is NA only when
there is no clarification). These rows lower agreement slightly on B1 and C3.

## What this means for the evaluation

- The human–human row is the **ceiling** for any automatic judge: the LLM judge
  ([`../llm_judge/analysis.md`](../llm_judge/analysis.md)) is compared against it, not against 1.0.
- With κ below 0.6 on most criteria, the rubric is not yet reliable enough to score dialogues at
  scale from a single annotator. C3 is closest. Tightening the A1 definitions (when a pronoun has
  one obvious referent; when "vague" applies) would lift A1, B1, C1a and C1b together.
- n = 50 is small: one changed label moves raw agreement by 2 points, and κ further.
