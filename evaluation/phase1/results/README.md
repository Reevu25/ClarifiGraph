# evaluation/phase1/results/

Outputs of the scripts in `../code/`. Open the `.html` files in a browser.

| File | What it is |
|---|---|
| `README.md` | This file. |
| `human_annotation/agreement_R_vs_S.csv` | R vs S: raw agreement and Cohen's κ per criterion. |
| `human_annotation/comparison_two.html` | R vs S side by side, disagreements highlighted. |
| `llm_judge/judge-labels.json` | The judge's labels for the 50 dialogues, with short rationales. |
| `llm_judge/agreement_judge_vs_R.csv` | Judge vs R, per criterion. |
| `llm_judge/agreement_judge_vs_S.csv` | Judge vs S, per criterion. |
| `llm_judge/comparison_three.html` | S \| R \| judge side by side, with the judge's rationale. |
| `balanced_recheck/judge-labels-balanced.json` | The judge's A1/A2/B1 labels on all 100 balanced samples. |
| `balanced_recheck/blind_view_unamb.txt` | What the judge saw for the 50 unambiguous samples (gold hidden). |
| `balanced_recheck/blind_view_shuffled.txt` | Input for the source-blind re-judging: 100 samples shuffled, ids hidden. |
| `balanced_recheck/blind_mapping_DONOTOPEN.json` | The sealed key for that shuffle, opened only after judging. |
