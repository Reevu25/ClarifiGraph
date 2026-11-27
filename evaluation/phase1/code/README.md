# evaluation/phase1/code/

Paths below are relative to `evaluation/phase1/`. No script calls an LLM — the judge's verdicts
are written into `build_judge_labels.py`, `score_balanced.py` and `score_blind_recheck.py`.

| File | What it does |
|---|---|
| `README.md` | This file. |
| `task_setup/build_tasks.py` | Builds the Label Studio tasks from the pipeline's `outputs/` → `data/task_setup/tasks.json`. Needs `--id-file`. |
| `human_annotation/agreement.py` | Per-criterion raw agreement and Cohen's κ between two label files → CSV. Default: R vs S → `results/human_annotation/agreement_R_vs_S.csv`. |
| `human_annotation/compare_two.py` | Side-by-side HTML of two label files → default `results/human_annotation/comparison_two.html`. |
| `llm_judge/build_judge_labels.py` | Writes the judge's verdicts in Label Studio format → `results/llm_judge/judge-labels.json`. |
| `llm_judge/compare_three.py` | S \| R \| judge side-by-side → `results/llm_judge/comparison_three.html`. |
| `balanced_recheck/build_balanced_tasks.py` | Merges the 50 ambiguous tasks with 50 unambiguous dialogues (from `outputs_unabg/` at the repo root, made on the `Un-abg-dialogueGen` branch, not in this repo) → `data/balanced_recheck/tasks_balanced.json`. |
| `balanced_recheck/score_balanced.py` | Judge verdicts on the 100 → `results/balanced_recheck/judge-labels-balanced.json`, and prints the confusion matrices. |
| `balanced_recheck/score_blind_recheck.py` | Scores the source-blind re-judging against gold, using `results/balanced_recheck/blind_mapping_DONOTOPEN.json`. |
