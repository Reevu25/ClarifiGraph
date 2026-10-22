# src/kg_extraction/

Stage 1: turns each story into a knowledge graph and writes all graphs to
`<output-dir>/coqa_abg_kg.json` as adjacency lists. Needs `OPENROUTER_API_KEY` and Neo4j
credentials in the root `.env`.

| File / folder | What it is |
|---|---|
| `README.md` | This file. |
| `run.py` | Entry point. `python src/kg_extraction/run.py --input <stories> [--ids-file F] [--limit N] [--model M] [--output-dir D] [--visualize]` — `--help` lists every flag. Usually called by `src/run_pipeline.py`. |
| `oie_pipeline/` | The pipeline modules, below. |

`oie_pipeline/`:

| Module | What it does |
|---|---|
| `pipeline.py` | Runs the steps in order for each story over Neo4j and returns the adjacency list. |
| `coreference.py` | Step 0 — replaces pronouns with the entities they refer to. |
| `triple_extraction.py` | Step 1 — extracts (subject, relation, object) triples. |
| `entity_resolution.py` | Step 2 — merges nodes naming the same entity (S-BERT candidates, LLM decides). |
| `relation_canonicalization.py` | Step 3 — merges relation names with the same meaning (S-BERT candidates, LLM decides). |
| `llm.py` | OpenRouter client used by every step. |
| `embeddings.py` | Local sentence-transformers embeddings for the S-BERT candidate search. |
| `io_utils.py` | Reads the stories file (`.json` / `.jsonl` / `.csv`), selects stories (`--ids-file` / `--limit`), saves output incrementally. |
| `config.py` | Settings and secrets, read from environment variables / `.env`. |
| `text_utils.py` | Shared text helpers. |
| `visualize.py` | Optional HTML view of a graph (`--visualize`). |
| `__init__.py` | Package marker. |
