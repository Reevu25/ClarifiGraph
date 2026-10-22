# Ambiguity-Detection Data Scaling — Batch-2 Preparation

Steps done **before** running the KG pipeline to produce the next chunk of synthetic training
data. We maintain **one growing ID file per annotator** and append each new batch below the
previous one.

## Source pool
- **628 unique ambiguous stories** extracted by the KG filtering step →
  `coqa_abg_ambiguous_stories.json` (a list of `{story_id, story}`; originally on the **KG_Gen**
  branch, now also materialized locally so the selection script can read it).
- Only **non-temporal** ambiguity stories are usable: the KG-based synthesis targets referential /
  agent-disambiguation ambiguity; time-dependency ("before/after event E") isn't modeled by a
  static KG, so **temporal-ambiguity stories are filtered out** before the pipeline.

## Annotator files (canonical — we keep appending to these)
| Annotator | File | Notes |
|---|---|---|
| Subham | `story_ids_batch_subham.txt` | only version |
| Reevu | `story_ids_batch_reevu.txt` | **the correct one** — 9 `yes` vs `story_ids_batch_reevu_annotated.txt`'s 4 `yes` (more `yes` = the real annotation). `_annotated.txt` is the older/superseded copy and is left untouched. |

Each line is `<story_id> : yes` (temporal ambiguity present) / `<story_id> : no` (not present).

## Batch 1 — already processed (150 stories = 75 + 75)
The first 75 lines of each file. Their **non-temporal (` : no`)** stories, in order subham → reevu,
were combined into `story_ids_batch_combined_no.txt` (131 of the 150) → fed to the KG pipeline →
`outputs/collapsed_datasets/` → all training/test data so far.
- ⚠️ Batch-1 was originally drawn with **`random.sample`, seed 42** (confirmed: it's the global
  best of seeds 0–200 × methods, recovering 118/131), but it is **not exactly reproducible** now —
  the source order drifted, so seed-42 sampling recovers 118 of 131, not all. Hence batch-2 uses a
  fresh, fully-reproducible rule (below) instead of trying to continue the original sample.

## Batch 2 — this step (200 stories = 100 + 100), by `select_next_batch.py` (then named `scaling_select_batch.py`)
1. **Exclude** the 150 already-annotated ids (from both batch files).
2. From the **478 remaining** (kept in source order), `random.seed(42)` **shuffle** and take **200**.
3. **Split**: first 100 → Subham, next 100 → Reevu.
4. **Append** the plain `story_id`s (one per line, **no marker yet**) **below** the existing 75 in
   `story_ids_batch_subham.txt` and `story_ids_batch_reevu.txt` → each file now **175 lines**
   (75 marked + 100 to-mark). Verified: 200 distinct, 0 overlap with the old 150, 0 subham↔reevu overlap.
   *(Note: the script guards against double-appending and ensures a trailing newline before
   appending — an earlier run without that guard glued the first id onto line 75 and was repaired.)*

## Manual step (to do next)
1. For each of the 100 new ids per file, read its story (in `coqa_abg_ambiguous_stories.json`) and
   append the temporality mark: ` : yes` if the ambiguity is **temporal**, ` : no` if not.
2. Combine the **non-temporal (` : no`)** new stories only, in order **Subham then Reevu**, into the
   next combined list (e.g. `story_ids_batch_combined_no_2.txt`).
3. Run the KG pipeline on that combined non-temporal list → new `collapsed_datasets` → convert to
   training data (as in batch 1) to scale the model's training set.

## Files
| Role | File |
|---|---|
| Source (628) | `../dataset-builder/coqa_abg_ambiguous_stories.json` (built by `build_abg_dataset.py`) |
| Selection code | `select_next_batch.py` (seed 42, reproducible, guarded) |
| Annotator files (75 marked + 100 new each) | `story_ids_batch_subham.txt`, `story_ids_batch_reevu.txt` |
| Batch-1 combined (non-temporal) | `story_ids_batch_combined_no.txt` |
| Batch-2 combined (to create after marking) | `story_ids_batch_combined_no_2.txt` |

## Reproduce / extend
`python select_next_batch.py` — appends the next `2*N_PER` (default 200) once the files are in a
clean pre-append state (guard aborts otherwise). Change `SEED` / `N_PER` at the top for future batches.
