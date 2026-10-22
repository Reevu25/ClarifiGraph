# src/kg_extraction/

Stage 1: turns each story into a knowledge graph and writes all graphs to
`<output-dir>/coqa_abg_kg.json` as adjacency lists. Needs `OPENROUTER_API_KEY` and Neo4j
credentials in the root `.env`.

| File / folder | What it is |
|---|---|
| `README.md` | This file. |
| `run.py` | Entry point. Usually called by `src/run_pipeline.py`; options below. |
| `oie_pipeline/` | The pipeline modules, below. |

## Running it on its own

```bash
python src/kg_extraction/run.py --input data/example_stories.json --output-dir outputs/kg --limit 2 --visualize
```

Through the runner, put these flags in `--stage1-args` (the runner sets `--input` and
`--output-dir` itself).

| Flag | Default | What it does |
|---|---|---|
| `--input` | *(required)* | Stories file, `.json` / `.jsonl` / `.csv`. Format: `docs/overview.md` → Input. |
| `--output-dir` | `Abg-CoQA-<model>` in the current folder | Where `coqa_abg_kg.json` is written. The runner passes `outputs/kg`. |
| `--model` | `qwen/qwen3.7-max` (or `MODEL` in `.env`) | OpenRouter model id used by every step. |
| `--free` | off | Use the model's free tier (adds `:free`). |
| `--ids-file` | none | Text file, one story id per line: process exactly those, in file order. If the file is missing, falls back to random sampling. |
| `--limit` | all | Max stories. With `--ids-file`: the first N listed. Without: a random sample of N. |
| `--seed` | `42` | Seed for that random sample. |
| `--sleep` | `0` | Seconds to wait between stories (rate limits). |
| `--no-coref` | off | Skip Step 0, coreference resolution. |
| `--no-entity-resolution` | off | Skip Step 2, entity resolution. |
| `--no-relation-canon` | off | Skip Step 3, relation canonicalization. |
| `--visualize` | off | Also save an HTML graph per story. |

Re-running with the same `--output-dir` skips stories already in its `coqa_abg_kg.json`.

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
