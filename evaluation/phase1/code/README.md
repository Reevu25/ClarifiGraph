# evaluation/phase1/code/

Paths below are relative to `evaluation/phase1/`. No script calls an LLM — the judge's verdicts
are written into `_build_judge_labels.py` and `build_balanced_judge.py`.

| File | What it does |
|---|---|
| `README.md` | This file. |
| `task_setup/build_tasks_v2.py` | Builds the Label Studio tasks from the pipeline's `outputs/` → `data/task_setup/tasks.json`. Needs `--id-file`. |
| `human_annotation/agreement.py` | Per-criterion raw agreement and Cohen's κ between two label files → CSV. Default: reevu vs subham → `results/human_annotation/agreement.csv`. |
| `human_annotation/compare_annotations.py` | Side-by-side HTML of two label files → default `results/human_annotation/comparison.html`. |
| `llm_judge/_build_judge_labels.py` | Writes the judge's verdicts in Label Studio format → `results/llm_judge/judge-labels.json`. |
| `llm_judge/compare_three.py` | subham \| reevu \| judge side-by-side → `results/llm_judge/comparison_three.html`. |
| `balanced_recheck/build_unabg_tasks.py` | Merges the 50 ambiguous tasks with 50 unambiguous dialogues (from `outputs_unabg/` at the repo root, made on the `Un-abg-dialogueGen` branch) → `data/balanced_recheck/tasks_balanced.json`. |
| `balanced_recheck/build_balanced_judge.py` | Judge verdicts on the 100 → `results/balanced_recheck/judge-labels-balanced.json`, and prints the confusion matrices. |
| `balanced_recheck/build_blind_recheck.py` | Scores the source-blind re-judging against gold, using `results/balanced_recheck/_shuffled_mapping_DONOTOPEN.json`. |
