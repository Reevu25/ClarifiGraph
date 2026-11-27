# Stage 1 — KG extraction

Turns each story into a knowledge graph of (subject, relation, object) triples and writes all
graphs to `<output-dir>/coqa_abg_kg.json`. Code: `src/kg_extraction/`. How it fits with Stage 2:
`overview.md`.

## Options

`src/kg_extraction/run.py`. Through the runner, put these in `--stage1-args`; the runner sets
`--input` and `--output-dir` itself.

| Flag | Default | What it does |
|---|---|---|
| `--input` | *(required)* | Stories file, `.json` / `.jsonl` / `.csv`. Each row needs story text (`story`, `text`, `passage` or `context`) and its CoQA story id (`id`, `story_id` or `_id`). A row without an id gets its row number, which Stage 2 can't find in CoQA. |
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

## Output

`<output-dir>/coqa_abg_kg.json`: one entry per story id, holding that story's graph as an
adjacency list — each source entity maps to its `[target, relation]` pairs. Part of a real entry
(the Ann Arbor story used in `overview.md`):

```json
"3mrnmeiqw56412sizp4x2hhph8pldd": {
  "Ann Arbor":            [["Founders' wives", "NAMED_AFTER"], ["Bur Oak trees", "NAMED_AFTER"], …],
  "kaw-goosh-kaw-nick":   [["Sound of Allen's sawmill", "NAMED_AFTER"]],
  "Ojibwa":               [["kaw-goosh-kaw-nick", "NAMED_SETTLEMENT"]],
  "John Allen":           [["Land speculator", "WORKED_AS"], ["Ann Arbor", "FOUNDED"], …],
  "Elisha Walker Rumsey": [["Land speculator", "WORKED_AS"], ["Ann Arbor", "FOUNDED"], …],
  …
}
```

Entity names are the node ids; relation names are upper-case with underscores. A story from which
no triple could be extracted gets an empty graph `{}`. A story that failed is stored as
`{"error": "<message>"}` and is retried on the next run.

The shape matters for Stage 2, which looks for a relation that several different nodes have —
here `NAMED_AFTER`, from *Ann Arbor* and from *kaw-goosh-kaw-nick*, with different answers — and
turns it into a clarification dialogue. So the graph should name each entity once (Step 2) and use
one name per relation meaning (Step 3).

### What a graph looks like

The full graph of the Ann Arbor story: 26 entities and 28 edges (triples). Arrows point from subject to
object and carry the relation name. Node colour shows the kind of entity, and the thick dark edges
are the `NAMED_AFTER` relation that Stage 2 turns into a dialogue. (The HTML written by
`--visualize` uses an automatic layout and a dark theme; nodes can be dragged and the layout
frozen.)

![Knowledge graph of the Ann Arbor story: Ann Arbor in the middle, the founders on the right, the Ojibwa name on the left](assets/kg_example.png)

*Ann Arbor* is named after the founders' wives and the Bur Oak trees; *kaw-goosh-kaw-nick*, the
Ojibwa name for the same town, after the sound of Allen's sawmill. A question like "What is the
town named after?" therefore depends on which name is meant — this is the dialogue shown in
`overview.md`.

The two founders, *John Allen* and *Elisha Walker Rumsey*, also share several relations
(`WORKED_AS`, `MARRIED_TO`, `PURCHASED`, `PURCHASED_FROM`, `FOUNDED`), but each leads to the same
answer for both, so they are not ambiguous and Stage 2 makes no dialogue from them.

Some errors in this graph are described at the end of this page, under "Errors in the example
graph".

## Flow

```mermaid
flowchart TD
    IN["Story text<br/>(one row of the stories file)"] --> CLR["Empty the Neo4j database"]
    CLR --> S0["<b>Step 0 · Coreference resolution</b><br/>LLM rewrites pronouns to the entities they name<br/><i>skip: --no-coref</i>"]
    S0 --> S1["<b>Step 1 · Triple extraction</b><br/>LLM extracts (subject, relation, object) triples"]
    S1 --> DB[("Neo4j graph<br/>entities = nodes, relations = edges")]
    DB --> S2["<b>Step 2 · Entity resolution</b><br/>similar names → LLM merges duplicate entities<br/><i>skip: --no-entity-resolution</i>"]
    S2 --> S3["<b>Step 3 · Relation canonicalization</b><br/>similar relation names → LLM merges synonyms<br/><i>skip: --no-relation-canon</i>"]
    S3 --> S4["<b>Step 4 · Export</b><br/>read all edges back as an adjacency list"]
    S4 --> OUT["coqa_abg_kg.json in --output-dir<br/>saved after every story"]
    OUT --> ST2(["Stage 2 · dialogue generation (--graph)"])
```

Steps 2 and 3 work on the graph stored in Neo4j: they change its nodes and edges in place, and
Step 4 reads the result back.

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

Each step has a safe fallback, so one bad LLM reply doesn't lose the story:
- Step 0: if the rewritten story is under half or over 2.5× the original length, the original text
  is used.
- Steps 2 and 3: a batch whose LLM reply can't be parsed is skipped; if the whole step fails, the
  story continues without it.

## Model choice

The default model is `qwen/qwen3.7-max`. We chose it by building the knowledge graphs of the same
10 Abg-CoQA training stories with five LLMs. Stage 2 was then run on each graph with the same
model (DeepSeek V4 Flash), so only the Stage 1 model changed. The author labelled every final
dialogue as ambiguous (positive) or not ambiguous (negative):

| Stage 1 model | Positive | Negative | Share positive |
|---|---|---|---|
| Qwen 3.7 Max | 28 | 0 | 100% |
| Claude Opus 4.7 | 18 | 2 | 90% |
| Kimi K2.6 | 16 | 5 | 76% |
| Owl Alpha | 18 | 6 | 75% |
| DeepSeek V4 Pro | 9 | 7 | 56% |

Owl Alpha was a stealth model: offered on OpenRouter before release, with its maker not
disclosed.

Qwen 3.7 Max gave the most positive dialogues and no negative ones. This is a small check: 10
stories, labelled by one person.

## Known limits

- Relation names are open-ended. Triple extraction is not limited to a fixed list of relations, so
  the same meaning can still end up under two names if Step 3 misses it, and Stage 2 then misses
  that ambiguity.
- Errors carry forward. A wrong coreference rewrite puts facts on the wrong entity. A wrong merge
  in Step 2 joins two different entities and can hide a real ambiguity; a missed merge leaves one
  entity under two names and can create a false one (in story `3zgvpd4g6thvng5j0gvlf0a9z1zzt3`,
  "Rudi" and "Rudy Saldia" are the same person but remain two entities). Stage 2's Step 4 removes
  some false ambiguities, but nothing later restores a missed one.
- One story at a time. The database is emptied for each story, so nothing is shared across
  stories.

## Troubleshooting

| Symptom | Cause and fix |
|---|---|
| `Missing required environment variable(s): …` | A key is missing from `.env` — set the named ones (see `.env.example`). |
| `❌ Connection failed: …` and the run stops | Neo4j can't be reached: check `NEO4J_URI` and credentials, and that the database is running (free Aura instances pause when idle). |
| Many `❌ Error on <story_id>` lines | Often LLM rate limits or timeouts — the message says which. Re-run the same command — failed stories are retried — and add `--sleep 5` to space out requests. |
| `ID file '…' not found — falling back to random sampling` | The `--ids-file` path is wrong; the run did **not** use your list. Stop it and fix the path. |
| Output written to an unexpected folder | Without `--output-dir`, output goes to `Abg-CoQA-<model>` in the current folder. The runner always passes `outputs/kg`. |
| `pyvis not installed` | Needed only for `--visualize`: `pip install pyvis`. |

## Errors in the example graph

Every edge in the Ann Arbor graph above is supported by the story, but the graph shows some of
the mistakes Stage 1 can make:

- The two founders married two different women, both named Ann. Nodes are identified by their
  name, so both `MARRIED_TO` edges point to a single *Ann* node.
- *kaw-goosh-kaw-nick* is the Ojibwa name for the same settlement as *Ann Arbor*, but no edge
  connects the two, so the graph shows them as separate places.
- *Founders' wives* and *Ann* refer to the same women but are separate nodes.
- Dates and amounts that are not tied to an entity are missing: the founding year (1824), the
  university's move (1837), the 1960s–70s, and the price per acre ($1.25).
