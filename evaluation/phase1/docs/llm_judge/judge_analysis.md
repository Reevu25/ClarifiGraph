# LLM-as-Judge — Results & Analysis

Judge: **Claude Opus 4.8** (via Claude Code), applying `judge_protocol.md` to the 50
clarification-dialogue samples in `evaluation/phase1/data/task_setup/tasks.json`. Criteria judged: **a1, a2,
c1a, c3** (with **b1** computed internally to gate c1a). The judge saw only the samples + the
rubric — never the human labels.

Reproduce (from `evaluation/phase1/`):
```
python code/llm_judge/_build_judge_labels.py        # -> results/llm_judge/judge-labels.json
python code/human_annotation/agreement.py results/llm_judge/judge-labels.json data/human_annotation/subham-labels.json results/llm_judge/agreement_judge_vs_subham.csv
python code/human_annotation/agreement.py results/llm_judge/judge-labels.json data/human_annotation/reevu-labels.json results/llm_judge/agreement_judge_vs_reevu.csv
python code/llm_judge/compare_three.py              # -> results/llm_judge/comparison_three.html
```

## Headline numbers (raw agreement % / Cohen's κ)

The **subham-vs-reevu** column is the human–human ceiling; the judge cannot be expected to beat it.

| Crit | subham vs reevu (ceiling) | judge vs subham | judge vs reevu |
|---|---|---|---|
| **a1** | 70% / 0.33 | 74% / **0.27** | 66% / 0.13 |
| **a2** | 94% / −0.03 | 98% / 0.00 | 96% / 0.00 |
| b1 | 70% / 0.16 | 76% / 0.13 | 72% / 0.01 |
| c1a | 72% / 0.20 | 72% / 0.17 | 70% / 0.03 |
| **c3** | 80% / 0.55 | 94% / **0.85** | 80% / 0.54 |

**Agrees with at least one human:** a1 41/50 · a2 50/50 · b1 44/50 · c1a 42/50 · c3 48/50.

## Reading the results

- **c3 (answer-leakage) is the standout.** The judge matches subham at κ=0.85 — *above* the
  human ceiling — and matches reevu at κ=0.54 (≈ the ceiling). This is the most objective
  criterion and the judge applies it consistently (leak ⟺ an option's text contains the very
  answer the branch's final delivers). This is the criterion to trust first for scaling.
- **a1 (query type) sits right at the human envelope.** κ=0.27 vs subham (ceiling 0.33) and
  0.13 vs reevu. The judge tracks subham more closely than reevu — expected, because reevu used
  "vague" 9× vs subham's 2× and the judge used it 3×, so the judge's distribution is closer to
  subham's. a1 is validatable and the judge is a credible third annotator, not an outlier.
- **a2 is uninformative by construction** (49–50/50 "no" for everyone). The judge agrees ~100%,
  which — per the plan — confirms *"priors don't pre-resolve"* rather than proving discrimination.
  No a2=yes case survived the judge's reasoning (the closest, sample 34/SUFFERS_FROM, is
  discussed in its note).
- **b1 and c1a disagreements are almost entirely inherited from a1, not independent.** Every b1
  "disagrees-with-both" case is also an a1 disagreement, and 6/8 c1a disagreements trace to the
  same a1 calls through the gate. They are one disagreement (about query type) counted three
  times, not three separate failures.

## Where the judge disagrees with BOTH humans (the cases worth reading)

These are the genuinely contested items — open them in `comparison_three.html`.

**a1 (9 cases)** — all on the three-way `unambiguous / ambiguous / vague` boundary:
- *Judge stricter via the pronoun-central rule* — PLAYED (#6), MEMBER_OF (#23), SERVED_AS (#24):
  judge = **unambiguous** ("his/he" → the story-central subject: Woods, JFK, JFK), both humans =
  ambiguous. This is a deliberate, rubric-grounded call (rubric #12), not a slip.
- *Humans split, judge took the middle* — LOCATED_IN (#0), USED (#5), DERIVED_FROM (#14): the two
  humans themselves disagreed (one **unambiguous**, one **vague**); the judge chose **ambiguous**
  between them.
- *Judge more skeptical of the ambiguity* — OWNED (#26) judge=**vague** vs both ambiguous;
  MEMBER_OF (#32) & REFERRED_TO_AS (#46) judge=**ambiguous** vs both unambiguous.

**c3 (2 cases)** — both are the judge being *more lenient* (yes/no-leak) than the humans:
EARNED (#30) and MEMBER_OF (#32). Judge=yes ("options name subjects; the figures/answers are not
stated"); humans read leakage. Worth a spot-check to decide who's right.

**b1 (6) / c1a (8)** — see above; overwhelmingly downstream of the a1 pronoun-central calls.

## Anti-bias check: a1 draft → final flips = 0

The 3-pass design commits a **blind** a1 draft (story+priors+query only), then reveals the
pipeline's clarification menu to *critique* it, then finalizes. Across all 50 samples the debias
step **never overturned** the blind draft — the judge's independent read of query type was not
swayed by seeing the pipeline's menu in a single case. (The critiques are recorded per-sample in
the `notes` field / `judge notes` column; several flag the menu as spurious or leaking, e.g. #18
where the menu offers "the narrator" as a referent for "he" that grammar forbids.) This is the
evidence that the judge acted as an independent expert rather than rubber-stamping the pipeline.

## Caveats

1. **Judge blindness** — the judge used only `tasks.json` + the rubric. One minor prior exposure:
   during the earlier c1a/c1b gate fix I saw b1/c1a human values on the ~16 over-clarified rows.
   a1/a2/c3 are unaffected; and the judge's over-clarified set (5 rows) is *smaller* than and
   partly disjoint from the humans', so it was not copying those values.
2. **Ceiling, not 1.0** — human–human κ (a1 0.33, c3 0.55; the rest near-zero/skewed) bounds what
   any judge can score. Read the "judge vs human" columns against the "subham vs reevu" column.
3. **a2 skew** — near-unanimous "no"; its high agreement is expected and, per your steer,
   acceptable — the value is the recorded reasoning, not a discriminative score.
4. **Single pass** — this is one judging run. Rationales + notes make every call auditable; a
   repeat run to measure judge self-consistency is a natural next step but out of scope here.
5. **c1a low-n effect** — c1a is gated to NA on over-clarified rows, so its effective non-NA
   sample is small and its κ is noisy; interpret with a1/b1 alongside it.
