# LLM-as-Judge

**Claude Opus 4.8** acting as a third annotator on the clarification-dialogue rubric, scored
against the two human annotators (S, R). Scope: criteria **A1** (query type), **A2**
(prior turns resolve it), **C1a** (clarification aim), **C3** (answer leakage), plus **B1**
(right action), which decides whether C1a applies and is scored like the others. The judge saw only the samples + the rubric — never the human labels.

This folder holds this README, `protocol.md` and `analysis.md`. The code and outputs
sit in `code/llm_judge/` and `results/llm_judge/`. Paths below are relative to `evaluation/phase1/`.

## Start here
- **`results/llm_judge/comparison_three.html`** — open in a browser. Side-by-side **S | R | judge** for
  every sample, disagreements highlighted, with the judge's per-criterion rationale + notes.
- **`docs/llm_judge/analysis.md`** — the write-up: headline agreement numbers, where the judge disagrees
  with both humans, and the anti-bias check. Read this second.

## Files
| File | What it contains |
|---|---|
| `docs/llm_judge/README.md` | This file. |
| `docs/llm_judge/protocol.md` | The method — rubric rules + the 3-pass procedure (blind draft → critique → debiased final) + output schema. |
| `docs/llm_judge/analysis.md` | Results, contested cases, caveats. |
| `results/llm_judge/judge-labels.json` | The judge's verdicts for all 50 samples + short rationales + notes, in Label-Studio format. |
| `results/llm_judge/agreement_judge_vs_S.csv` / `agreement_judge_vs_R.csv` | Per-criterion raw agreement % + Cohen's κ vs each human. |
| `results/llm_judge/comparison_three.html` | 3-way side-by-side viewer (generated). |
| `code/llm_judge/build_judge_labels.py` | Builds `judge-labels.json` (dialogue from `data/task_setup/tasks.json` + verdicts). |
| `code/llm_judge/compare_three.py` | Builds `comparison_three.html`. |

## Reproduce
From `evaluation/phase1/`:
```
python code/llm_judge/build_judge_labels.py        # -> results/llm_judge/judge-labels.json
python code/human_annotation/agreement.py results/llm_judge/judge-labels.json data/human_annotation/S-labels.json results/llm_judge/agreement_judge_vs_S.csv
python code/human_annotation/agreement.py results/llm_judge/judge-labels.json data/human_annotation/R-labels.json results/llm_judge/agreement_judge_vs_R.csv
python code/llm_judge/compare_three.py              # -> results/llm_judge/comparison_three.html
```

## One-line takeaway
c3 (answer-leakage) is the strongest: κ=0.85 vs S, above the human–human ceiling. a1 (query
type) sits inside the human envelope (κ=0.27 vs S; ceiling 0.33). Read judge alignment
relative to the S-vs-R row, not to 1.0.
