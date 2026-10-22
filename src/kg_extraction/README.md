# src/kg_extraction/

Stage 1: story → knowledge graph. Options, notes and how each step works:
`docs/kg_extraction.md`.

| File / folder | What it is |
|---|---|
| `README.md` | This file. |
| `run.py` | Entry point. Usually called by `src/run_pipeline.py`. |
| `oie_pipeline/` | The pipeline modules, below. |

`oie_pipeline/`:

| Module | What it does |
|---|---|
| `pipeline.py` | Runs the steps in order for each story over Neo4j and returns the adjacency list. |
| `coreference.py` | Step 0 — replaces pronouns with the entities they refer to. |
| `triple_extraction.py` | Step 1 — extracts (subject, relation, object) triples and writes them to Neo4j. |
| `entity_resolution.py` | Step 2 — merges nodes naming the same entity. |
| `relation_canonicalization.py` | Step 3 — merges relation names with the same meaning. |
| `llm.py` | OpenRouter client used by every step. |
| `embeddings.py` | Local sentence-transformers embeddings for the merge-candidate search. |
| `io_utils.py` | Reads the stories file, selects stories (`--ids-file` / `--limit`), saves output after every story. |
| `config.py` | Settings and secrets, read from environment variables / `.env`. |
| `text_utils.py` | Shared text helpers. |
| `visualize.py` | Optional HTML view of a graph (`--visualize`). |
| `__init__.py` | Package marker. |
