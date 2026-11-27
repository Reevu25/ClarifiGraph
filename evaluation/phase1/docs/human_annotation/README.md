# Human annotation

Two annotators (R, S) labelled the same 50 dialogues on the rubric. The results and what
they mean are in [`Results.md`](Results.md).

| File | What it is |
|---|---|
| `README.md` | This file. |
| `Results.md` | How the annotators rated the dialogues, their agreement per criterion, and where they differ. |

To recreate `results/human_annotation/agreement_R_vs_S.csv` and
`results/human_annotation/comparison_two.html` from the labels in `data/human_annotation/`, run
from `evaluation/phase1/` (R vs S is the default pair):

```
python code/human_annotation/agreement.py

python code/human_annotation/compare_two.py
```
