# data/dataset-prep/

How the stories we ran the pipeline on were chosen. Two steps: build one file of every Abg-CoQA
story that has an ambiguous turn, then have humans drop the stories whose ambiguity is about time
("before or after event E") — a static knowledge graph can't model that, so the pipeline can't
produce those clarifications.

```
external/coqa_abg_train.json
 └─ dataset-builder/build_abg_dataset.py  ─►  coqa_abg_ambiguous_stories.json  (628 stories)
     └─ non-temporal_curation/select_next_batch.py  ─►  100 new ids per annotator, per batch
         └─ each annotator marks every id  ": yes" (temporal) or ": no"
             └─ non-temporal_curation/combine_batch.py  ─►  story_ids_batch_combined_no.txt  (474 ids so far)
                 └─ pipeline:  --stage1-args "--ids-file <that file>"
```

| File / folder | What it is |
|---|---|
| `README.md` | This file. |
| `dataset-builder/` | Builds the 628-story input file from Abg-CoQA. |
| `non-temporal_curation/` | The human-in-the-loop filter: batch selection, the annotators' yes/no marks, and the combined id lists. All committed — it is the only record of these decisions. |
