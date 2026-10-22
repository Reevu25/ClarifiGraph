# Pipeline overview

The pipeline has two stages that run one after the other. `src/run_pipeline.py` runs both and
hands Stage 1's graph to Stage 2, so you don't copy paths between two commands.

```
stories file ─► Stage 1: kg_extraction ─► outputs/kg/coqa_abg_kg.json ─► Stage 2: dialogue_generation ─► outputs/collapsed_datasets/
                (story -> knowledge graph)                                 (graph -> clarification dialogues)
```

## Input

A stories file: `.json`, `.jsonl` or `.csv`. Each row needs an id (`id`, `story_id` or `_id`) and
the story text (`story`, `text`, `passage` or `context`). See `data/example_input_stories.json`.

- Default input: `data/dataset-prep/dataset-builder/coqa_abg_ambiguous_stories.json` — the 628
  Abg-CoQA training stories that contain an ambiguous turn. Build it with
  `python data/dataset-prep/dataset-builder/build_abg_dataset.py` (not committed).
- To run only some stories, pass Stage 1 an ids file — plain ids, one per line
  (`--stage1-args "--ids-file <file>"`). Our curated list is
  `data/dataset-prep/non-temporal_curation/story_ids_batch_combined_no.txt`.

## Stage 1 — KG extraction (`src/kg_extraction/`)

Entry point `run.py`. For each story, one LLM (via OpenRouter) does:

0. **Coreference resolution** — rewrites pronouns to the entities they refer to (`--no-coref` to skip).
1. **Triple extraction** — (subject, relation, object) triples, written to Neo4j.
2. **Entity resolution** — merges nodes that name the same entity (`--no-entity-resolution`).
3. **Relation canonicalization** — merges relation names that mean the same thing (`--no-relation-canon`).
4. **Export** — each story's graph as an adjacency list into `<output-dir>/coqa_abg_kg.json`.

Needs `OPENROUTER_API_KEY` and the Neo4j credentials in `.env`. Resumable: story ids already in
the output file are skipped.

## Stage 2 — dialogue generation (`src/dialogue_generation/`)

Entry point `run_kg_pipeline_v2.py`, run as a module from `src/`
(`python -m dialogue_generation.run_kg_pipeline_v2`); the runner does this for you. Each step
skips work already on disk, so a re-run resumes.

| Step | What it does | Output under `outputs/` |
|---|---|---|
| 0 | Takes story text from CoQA (`data/external/coqa-train-v1.0.json`) | `stories/` |
| 1 | No LLM. Finds relations that several different entities share in the graph — each is a candidate ambiguity — and builds a disambiguation tree for it | `algo_ambiguity_tree/` |
| 2a | Writes K unambiguous turns that come before the ambiguous one (`--prior-turns K`, default 2) | stored with Step 2 |
| 2b | LLM writes the clarification dialogue for each tree branch | `conversational_ambiguity_trees/`, `conversational_datasets/`, `tree_visualizations/` |
| 3 | LLM rewrites the turns to sound natural, keeping the tree structure | `postprocessed_*` |
| 4 | LLM removes ambiguities that are false positives given the story | `collapsed_*` — **the final dataset** |

LLM backends are tried in order Gemini → GROQ → OpenRouter, with keys from `.env`
(`--openrouter-provider` routes to OpenRouter only).

## More detail

Per-stage docs (`docs/kg_extraction/`, `docs/dialogue_generation/`) are still to be written. Until
then, each module's docstring is the reference.
