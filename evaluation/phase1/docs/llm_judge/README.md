# LLM-as-Judge

**Claude Opus 4.8** acting as a third annotator on the clarification-dialogue rubric, scored
against the two human annotators (subham, reevu). Scope: criteria **a1** (query type), **a2**
(priors-resolve), **c1a** (clarification aim), **c3** (answer-leakage); **b1** is computed
internally to gate c1a. The judge saw only the samples + the rubric — never the human labels.

This folder holds this README, `judge_protocol.md` and `judge_analysis.md`. The code and outputs
sit in `code/llm_judge/` and `results/llm_judge/`. Paths below are relative to `evaluation/phase1/`.

## Start here
- **`results/llm_judge/comparison_three.html`** — open in a browser. Side-by-side **subham | reevu | judge** for
  every sample, disagreements highlighted, with the judge's per-criterion rationale + notes.
- **`docs/llm_judge/judge_analysis.md`** — the write-up: headline agreement numbers, where the judge disagrees
  with both humans, and the anti-bias check. Read this second.

## Files
| File | What it contains |
|---|---|
| `docs/llm_judge/README.md` | This file. |
| `docs/llm_judge/judge_protocol.md` | The method — rubric rules + the 3-pass procedure (blind draft → critique → debiased final) + output schema. |
| `docs/llm_judge/judge_analysis.md` | Results, contested cases, caveats. |
| `results/llm_judge/judge-labels.json` | The judge's verdicts for all 50 samples + short rationales + notes, in Label-Studio format. |
| `results/llm_judge/agreement_judge_vs_subham.csv` / `agreement_judge_vs_reevu.csv` | Per-criterion raw agreement % + Cohen's κ vs each human. |
| `results/llm_judge/comparison_three.html` | 3-way side-by-side viewer (generated). |
| `code/llm_judge/_build_judge_labels.py` | Builds `judge-labels.json` (dialogue from `data/task_setup/tasks.json` + verdicts). |
| `code/llm_judge/compare_three.py` | Builds `comparison_three.html`. |

## Reproduce
From `evaluation/phase1/`:
```
python code/llm_judge/_build_judge_labels.py        # -> results/llm_judge/judge-labels.json
python code/human_annotation/agreement.py results/llm_judge/judge-labels.json data/human_annotation/subham-labels.json results/llm_judge/agreement_judge_vs_subham.csv
python code/human_annotation/agreement.py results/llm_judge/judge-labels.json data/human_annotation/reevu-labels.json results/llm_judge/agreement_judge_vs_reevu.csv
python code/llm_judge/compare_three.py              # -> results/llm_judge/comparison_three.html
```

## One-line takeaway
c3 (answer-leakage) is the strongest: κ=0.85 vs subham, above the human–human ceiling. a1 (query
type) sits inside the human envelope (κ=0.27 vs subham; ceiling 0.33). Read judge alignment
relative to the subham-vs-reevu row, not to 1.0.
