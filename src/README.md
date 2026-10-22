# src/

The pipeline code. How the parts connect is in `docs/overview.md`.

| File / folder | What it is |
|---|---|
| `README.md` | This file. |
| `run_pipeline.py` | Runs Stage 1 then Stage 2 and passes Stage 1's graph to Stage 2. Usage, options and notes: `docs/overview.md`. |
| `kg_extraction/` | Stage 1 — story → knowledge graph (LLM + Neo4j). |
| `dialogue_generation/` | Stage 2 — knowledge graph → clarification dialogues. |
