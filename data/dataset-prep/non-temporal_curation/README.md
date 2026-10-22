# data/dataset-prep/non-temporal_curation/

The human filter that keeps only stories whose ambiguity is **not** about time. Each annotator
has one file that grows by one batch at a time; each line is `<story_id> : yes` (temporal
ambiguity — drop) or `<story_id> : no` (keep).

| File | What it is |
|---|---|
| `README.md` | This file. |
| `select_next_batch.py` | Picks the next batch: 100 story ids per annotator not yet seen, from `../dataset-builder/coqa_abg_ambiguous_stories.json` (seed 42), appended unmarked to the two annotator files. Refuses to run while any existing line is unmarked. |
| `combine_batch.py` | After marking: takes one batch's `: no` ids from both annotators (reevu, then subham), writes them to `kept_ids_batch<N>.txt` and appends them to `kept_ids.txt`. Refuses to combine a batch twice. |
| `batches.json` | Batch bookkeeping: new rows per annotator per batch (75, 100, 100), which batches are combined (1–3), file names. |
| `reevu_marks.txt` | Reevu's marks: 275 ids (32 yes, 243 no). |
| `subham_marks.txt` | Subham's marks: 275 ids (44 yes, 231 no). |
| `kept_ids.txt` | **The main list**: all 474 kept (`: no`) ids from batches 1–3, in order, plain ids. Pass it to the pipeline as `--ids-file`. |
| `kept_ids_batch2.txt` | Only batch 2's kept ids (175) — to run the pipeline on the new stories only. |
| `kept_ids_batch3.txt` | Only batch 3's kept ids (168). |
| `test_ids.txt` | The same marking for 107 Abg-CoQA **test** stories (25 yes, 82 no). Used by `evaluation/phase2/` test builders, which keep the 82 `no` stories. |
| `batch2_notes.md` | Notes written while preparing batch 2. |

Batch 1 (131 kept of 150) + batch 2 (175) + batch 3 (168) = 474. Batch 3 was marked by Claude on
both annotators' blocks; a human then checked only the `yes` marks and turned 12 of the 44 back to
`no` (see `batches.json`).

**Caution:** `kept_ids.txt` grows every time a batch is combined.
`evaluation/phase2/` reads the whole file — see `evaluation/phase2/README.md` before adding a batch.
