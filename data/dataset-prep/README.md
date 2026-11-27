# data/dataset-prep/

How the stories we ran the pipeline on were made and chosen. First, one file of every Abg-CoQA
training story that has an ambiguous turn. Then the stories whose ambiguity is about time
("before or after event E") are dropped: a static knowledge graph can't model that, so the
pipeline can't produce those clarifications. The two annotators marked batches 1–2 by hand;
batch 3 was marked by an LLM and checked by an annotator (`non-temporal_curation/README.md`).

## What produces what

One line per step — `input ──[ what runs ]──► output`:

```
1. external/coqa_abg_train.json        ──[ dataset-builder/build_ambiguous_stories.py ]──►  dataset-builder/coqa_abg_ambiguous_stories.json   (628 unique stories)
2. coqa_abg_ambiguous_stories.json     ──[ non-temporal_curation/select_next_batch.py ]──►  100 new, unmarked ids appended to each of R_marks.txt, S_marks.txt
3. R_marks.txt, S_marks.txt   ──[ each annotator, by hand ]──────────────────────►  every new id marked  ": yes" (temporal ambiguity)  or  ": no"
4. R_marks.txt, S_marks.txt   ──[ non-temporal_curation/combine_batch.py ]──────►  this batch's ": no" ids: kept_ids_batch<N>.txt, also appended to kept_ids.txt (474 ids)
5. kept_ids.txt                        ──[ src/run_pipeline.py --stage1-args "--ids-file …" ]──►  the stories the pipeline runs on
```

Steps 2–4 repeat once per batch (3 batches so far). The Abg-CoQA **test** stories were marked for
evaluation by an LLM (Claude Opus 5.5) and checked by the authors; that file (`test_ids.txt`) and
its flow are in `evaluation/phase2/code/build_data/`.

| File / folder | What it is |
|---|---|
| `README.md` | This file. |
| `dataset-builder/` | Step 1: builds the 628-story input file from Abg-CoQA. |
| `non-temporal_curation/` | Steps 2–4: batch selection, the annotators' yes/no marks, and the kept-id lists. All committed — it is the only record of these decisions. |
