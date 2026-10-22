# evaluation/phase1/docs/

One folder per topic. Each topic's README lists that topic's code, data and results.

| File | What it is |
|---|---|
| `README.md` | This file. |
| `task_setup/README.md` | Labeller guide: the files, how to read the rubric, how to set up Label Studio and label. |
| `human_annotation/README.md` | How to recompute the reevu-vs-subham agreement. |
| `llm_judge/README.md` | The LLM judge: what it judged, files, how to reproduce, one-line takeaway. **Start here.** |
| `llm_judge/judge_protocol.md` | The judge's method: rubric rules, the 3-pass procedure, output format. |
| `llm_judge/judge_analysis.md` | Results: agreement numbers, where the judge disagrees with both humans, caveats. |
| `balanced_recheck/README.md` | The balanced 100-sample check: files, headline numbers, how to reproduce. |
| `balanced_recheck/balanced_analysis.md` | Results: confusion matrices, recall by difficulty, the source-blind re-check, caveats. |
