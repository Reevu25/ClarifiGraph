# evaluation/phase1/docs/

One folder per topic. Each topic's README lists that topic's code, data and results.

| File | What it is |
|---|---|
| `README.md` | This file. |
| `task_setup/README.md` | Labeller guide: the files, how to read the rubric, how to set up Label Studio and label, and every criterion's values (§6). |
| `human_annotation/README.md` | How to recompute the reevu-vs-subham agreement. |
| `human_annotation/Results.md` | Results: how the two annotators rated the dialogues, how far they agree, and where they differ. |
| `llm_judge/README.md` | The LLM judge: what it judged, files, how to reproduce, one-line takeaway. **Start here.** |
| `llm_judge/protocol.md` | The judge's method: rubric rules, the 3-pass procedure, output format. |
| `llm_judge/analysis.md` | Results: agreement numbers, where the judge disagrees with both humans, caveats. |
| `balanced_recheck/README.md` | The balanced 100-sample check: files, headline numbers, how to reproduce. |
| `balanced_recheck/analysis.md` | Results: confusion matrices, recall by difficulty, the source-blind re-check, caveats. |
