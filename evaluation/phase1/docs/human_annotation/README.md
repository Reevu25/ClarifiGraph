# Human annotation

Two annotators (reevu, subham) labelled the same 50 dialogues on the rubric. The results and what
they mean are in [`Results.md`](Results.md).

| File | What it is |
|---|---|
| `README.md` | This file. |
| `Results.md` | How the annotators rated the dialogues, their agreement per criterion, and where they differ. |

To recreate `results/human_annotation/agreement_reevu_vs_subham.csv` and
`results/human_annotation/comparison_two.html` from the labels in `data/human_annotation/`, run
from `evaluation/phase1/` (reevu vs subham is the default pair):

```
python code/human_annotation/agreement.py

python code/human_annotation/compare_two.py
```
