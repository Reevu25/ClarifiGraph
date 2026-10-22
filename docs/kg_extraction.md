# Stage 1 — KG extraction

Turns each story into a knowledge graph of (subject, relation, object) triples and writes all
graphs to `<output-dir>/coqa_abg_kg.json`. Code: `src/kg_extraction/`. How it fits with Stage 2:
`overview.md`.

## Options

`src/kg_extraction/run.py`. Through the runner, put these in `--stage1-args`; the runner sets
`--input` and `--output-dir` itself.

| Flag | Default | What it does |
|---|---|---|
| `--input` | *(required)* | Stories file, `.json` / `.jsonl` / `.csv`. Each row needs an id (`id`, `story_id` or `_id`) and story text (`story`, `text`, `passage` or `context`). |
| `--output-dir` | `Abg-CoQA-<model>` in the current folder | Where `coqa_abg_kg.json` (and `--visualize` HTML) is written. The runner passes `outputs/kg`. |
| `--model` | `qwen/qwen3.7-max` (or `MODEL` in `.env`) | OpenRouter model id used by every step. |
| `--free` | off | Use the model's free tier (adds `:free`). |
| `--ids-file` | none | Text file, one story id per line: process exactly those, in file order. If the file is missing, falls back to random sampling. |
| `--limit` | all | Max stories. With `--ids-file`: the first N listed. Without: a random sample of N. |
| `--seed` | `42` | Seed for that random sample. |
| `--sleep` | `0` | Seconds to wait between stories (rate limits). |
| `--no-coref` | off | Skip Step 0, coreference resolution. |
| `--no-entity-resolution` | off | Skip Step 2, entity resolution. |
| `--no-relation-canon` | off | Skip Step 3, relation canonicalization. |
| `--visualize` | off | Also save an HTML view of each story's graph, `<story_id>.html`. |

Settings read only from `.env` (see `.env.example`):

| Variable | Default | What it does |
|---|---|---|
| `OPENROUTER_API_KEY` | *(required)* | Key for the LLM used by every step. |
| `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD` | *(required; username `neo4j`)* | The Neo4j database the graph is built in. |
| `ENTITY_SIM_THRESHOLD` | `0.55` | Embedding similarity above which two entity names become merge candidates (Step 2). |
| `RELATION_SIM_THRESHOLD` | `0.55` | Same, for relation names (Step 3). |
| `EMBEDDING_MODEL` | `all-MiniLM-L6-v2` | Local sentence-transformers model for those similarities. |

Example, from the repo root:

```bash
python src/kg_extraction/run.py --input data/example_stories.json --output-dir outputs/kg --limit 2 --visualize
```

**Notes:**
- **It empties the Neo4j database before every story** (`MATCH (n) DETACH DELETE n`). Use a
  database that holds nothing else.
- Resumes: the output file is rewritten after every story, and a re-run with the same
  `--output-dir` skips story ids already in it.

## The steps

Each story goes through these in order (`oie_pipeline/pipeline.py`). One LLM, via OpenRouter, is
shared by every step.

0. **Coreference resolution** (`coreference.py`). The LLM rewrites the story so pronouns and other
   references name their entity ("he" → "James"). Triples taken from the rewritten text then
   point at real entities, not pronouns.
1. **Triple extraction** (`triple_extraction.py`). The LLM extracts (subject, relation, object)
   triples from the text (open information extraction: relation names are not from a fixed
   list). They are written to Neo4j as entity nodes and relation edges.
2. **Entity resolution** (`entity_resolution.py`). Finds nodes that name the same entity
   ("James" / "James Smith"). Candidate pairs come from embedding similarity above
   `ENTITY_SIM_THRESHOLD`; the LLM, given the story, decides in batches which pairs to merge.
   Merged nodes keep all their edges.
3. **Relation canonicalization** (`relation_canonicalization.py`). Same idea for relation names
   that mean the same thing (`WORKS_AS` / `EMPLOYED_AS`): similar names become candidates, the LLM
   decides, and the edges are renamed to one name.
4. **Export** (`pipeline.py`). Reads every edge back from Neo4j and stores the story's graph as an
   adjacency list, `{source: [[target, relation], …]}`, under the story id in
   `coqa_abg_kg.json`. This is Stage 2's `--graph` input.

Steps 2 and 3 matter for Stage 2: Stage 2 finds ambiguity as *one relation name shared by several
different entities*. Unmerged duplicate entities would look like false ambiguities; unmerged
synonym relations would hide real ones.
