# Pipeline overview

How to run the pipeline and what each stage does, at a high level. Every option of each stage,
and how its steps work: `kg_extraction.md` and `dialogue_generation.md` in this folder.

## What you need

| Item | Needed by | Where to set it up |
|---|---|---|
| Python packages | both stages | `pip install -r requirements.txt` |
| A Neo4j database that holds nothing else — Stage 1 empties it before every story | Stage 1 | `NEO4J_URI`, `NEO4J_USERNAME`, `NEO4J_PASSWORD` in `.env` |
| An OpenRouter key | Stage 1 (and Stage 2 when no Gemini or GROQ key is set) | `OPENROUTER_API_KEY` in `.env` |
| A Gemini and/or GROQ key | Stage 2 (optional: without them Stage 2 uses OpenRouter) | `GEMINI_API_KEY`, `GROQ_API_KEY` in `.env` |
| `coqa-train-v1.0.json` | Stage 2 (story text) | download into `data/external/` (`data/external/README.md`) |
| A stories file | Stage 1 | build it from `coqa_abg_train.json`, or start with `data/example_stories.json` (below, "Input") |

Copy `.env.example` to `.env` at the repo root to start. The Gemini and GROQ lines are commented
out: uncomment only the keys you have, since a placeholder value counts as a key.

## Notes — read before running

- **Both stages resume.** Re-running the same command skips work already done: Stage 1 skips story
  ids already in its output file; each Stage 2 step checks what is already on disk. Safe to re-run
  after an interruption. Exception: changing `--prior-turns` on an existing `outputs/` re-runs
  Step 2 but not Steps 3–4, which keep the old K. Delete the Step 2–4 output folders first
  ([details](dialogue_generation.md#re-running-and-resuming)).
- **`--output-dir` is how the graph is handed over.** Stage 1 writes `<output-dir>/coqa_abg_kg.json`
  and the runner passes that file to Stage 2 as `--graph`. Don't set `--graph` yourself in
  `--stage2-args` unless you mean to override that.
- **Stage 2 runs as a module from `src/`** (`python -m dialogue_generation.run_kg_pipeline_v2`),
  because it uses relative imports. The runner does this; it only matters if you run Stage 2 by hand.
- **Running the two stages separately: point Stage 2 at Stage 1's file.** On its own, Stage 1
  writes to `Abg-CoQA-<model>/` in the current folder, but Stage 2 reads
  `outputs/kg/coqa_abg_kg.json` by default. So either run Stage 1 from the repo root with
  `--output-dir outputs/kg`, or pass Stage 2 `--graph` with the path to Stage 1's
  `coqa_abg_kg.json`. Stage 2 runs from `src/`, so a relative `--graph` is read from `src/`
  (e.g. `--graph ../outputs/kg/coqa_abg_kg.json`); an absolute path avoids this. Stage 2 always
  writes its own output to `outputs/` at the repo root.
- **All output goes to `outputs/`** at the repo root (gitignored). The final dialogues are in
  `outputs/collapsed_datasets/`.

```
stories file ─► Stage 1: kg_extraction ─► outputs/kg/coqa_abg_kg.json ─► Stage 2: dialogue_generation ─► outputs/collapsed_datasets/
                (story -> knowledge graph)                                 (graph -> clarification dialogues)
```

## How to run

`src/run_pipeline.py` runs Stage 1 then Stage 2 in one call. Neither stage's own script is changed
by it, and any stage flag it doesn't expose can be passed through as a quoted string. The flags of
each stage, with their defaults, are listed in that stage's doc: `kg_extraction.md` (Stage 1) and
`dialogue_generation.md` (Stage 2).

```bash
# both stages, defaults
python src/run_pipeline.py

# try it on the 3 example stories
python src/run_pipeline.py --input data/example_stories.json

# pass stage flags through (quoted, one string each)
python src/run_pipeline.py --stage1-args "--limit 50 --model qwen/qwen3.7-max"
python src/run_pipeline.py --stage2-args "--prior-turns 2 --skip-step4"

# only the curated stories
python src/run_pipeline.py --stage1-args "--ids-file data/dataset-prep/non-temporal_curation/kept_ids.txt"

# only one stage
python src/run_pipeline.py --skip-stage1        # graph already extracted
python src/run_pipeline.py --skip-stage2        # extraction only

# limit Stage 2 to some stories (Stage 1 still runs on the whole input; add
# --skip-stage1 if the graph already exists, or limit Stage 1 with --ids-file)
python src/run_pipeline.py --skip-stage1 --story-ids id1,id2

# print both commands without running them
python src/run_pipeline.py --dry-run --stage1-args "--limit 5"
```

Runner options:

| Flag | Default | What it does |
|---|---|---|
| `--input` | `data/dataset-prep/dataset-builder/coqa_abg_ambiguous_stories.json` | Stage 1's stories file |
| `--output-dir` | `outputs/kg` | Stage 1's output folder; Stage 2 reads `<this>/coqa_abg_kg.json` |
| `--story-ids` | *(every story in the graph)* | comma-separated, passed to Stage 2 only |
| `--skip-stage1` | off | skip Stage 1 |
| `--skip-stage2` | off | skip Stage 2 |
| `--dry-run` | off | print both full commands, run neither |
| `--stage1-args` | `""` | extra flags for Stage 1 — all listed in `kg_extraction.md` |
| `--stage2-args` | `""` | extra flags for Stage 2 — all listed in `dialogue_generation.md` |

## Input

A stories file: `.json`, `.jsonl` or `.csv`. Each row needs the story text (`story`, `text`,
`passage` or `context`) and its CoQA story id (`id`, `story_id` or `_id`). A row without an id gets
its row number instead, and Stage 2 then can't find that story in CoQA. See
`data/example_stories.json`.

- Default input: `data/dataset-prep/dataset-builder/coqa_abg_ambiguous_stories.json` — the 628
  Abg-CoQA training stories that contain an ambiguous turn. Build it with
  `python data/dataset-prep/dataset-builder/build_ambiguous_stories.py` (not committed).
- To run only some stories, give Stage 1 an ids file: plain ids, one per line
  (`--stage1-args "--ids-file <file>"`). Our curated list is
  `data/dataset-prep/non-temporal_curation/kept_ids.txt`.

## Stage 1 — KG extraction (`src/kg_extraction/`)

For each story, one LLM (via OpenRouter) does:

0. **Coreference resolution** — rewrites pronouns to the entities they refer to.
1. **Triple extraction** — (subject, relation, object) triples, written to Neo4j.
2. **Entity resolution** — merges nodes that name the same entity.
3. **Relation canonicalization** — merges relation names that mean the same thing.
4. **Export** — each story's graph as an adjacency list into `<output-dir>/coqa_abg_kg.json`.

Needs `OPENROUTER_API_KEY` and the Neo4j credentials in `.env`, and **empties the Neo4j database
before every story** — use one that holds nothing else. Every option and each step in detail:
`kg_extraction.md`.

## Stage 2 — dialogue generation (`src/dialogue_generation/`)

| Step | What it does | Output under `outputs/` |
|---|---|---|
| 0 | Takes story text from CoQA (`data/external/coqa-train-v1.0.json`) | `stories/` |
| 1 | No LLM. Finds relations that several different entities share in the graph — each is a candidate ambiguity — and builds a clarification tree for it | `algo_ambiguity_tree/` |
| 2a | Writes K unambiguous turns that come before the ambiguous one (default K = 2) | stored with Step 2 |
| 2b | LLM writes the clarification dialogue for each tree branch | `conversational_ambiguity_trees/`, `conversational_datasets/`, `tree_visualizations/` |
| 3 | LLM rewrites the turns to sound natural, keeping the tree structure | `postprocessed_*` |
| 4 | LLM removes ambiguities that are false positives given the story | `collapsed_*` — **the final dataset** |

The LLM backend is chosen from the keys found in `.env`: Gemini (falling back to GROQ on a failed
request) if either key is set, otherwise OpenRouter; `--openrouter-provider` forces OpenRouter.
With `--openrouter-api-key` or `--model openrouter/…`, GROQ is never used: Gemini if a Gemini key
is found, otherwise OpenRouter.
Every option (backends and models, K, skipping steps, …) and each step in detail:
`dialogue_generation.md`.

## Example: one story through the pipeline

Real output from our run, for story `3mrnmeiqw56412sizp4x2hhph8pldd`.

**Input** — one row of the stories file (text shortened):

```json
{"story_id": "3mrnmeiqw56412sizp4x2hhph8pldd",
 "story": "Ann Arbor was founded in 1824, named for wives of the village's founders and the stands of Bur Oak trees. … Allen and Rumsey decided to name it for their wives, both named Ann, … The local Ojibwa named the settlement kaw-goosh-kaw-nick, after the sound of Allen's sawmill."}
```

**Stage 1** — part of the story's knowledge graph (9 source entities, 28 edges in all):

```
Ann Arbor            ──NAMED_AFTER──►       Founders' wives
Ann Arbor            ──NAMED_AFTER──►       Bur Oak trees
kaw-goosh-kaw-nick   ──NAMED_AFTER──►       Sound of Allen's sawmill
Ojibwa               ──NAMED_SETTLEMENT──►  kaw-goosh-kaw-nick
John Allen           ──WORKED_AS──►         Land speculator
Elisha Walker Rumsey ──WORKED_AS──►         Land speculator
```

**Stage 2** — `NAMED_AFTER` starts at two nodes with different answers: *Ann Arbor* and the Ojibwa
name for the same town, *kaw-goosh-kaw-nick*. So "What is the town named after?" cannot be
answered without asking which name is meant. Other shared relations here
(`WORKED_AS`, `FOUNDED`, `MARRIED_TO`, …) give both founders the *same* answer, so they are not
real ambiguities and produce no dialogue. The final dialogue, as one conversation per branch:

```
user:       How much did the 640 acres of land sell for?            ┐ prior turns (Step 2a),
assistant:  The 640 acres of land were purchased for $800.          │ the same for both branches
user:       What is the name of Elisha Walker Rumsey's wife?        │
assistant:  His wife was named Ann.                                 ┘
user:       What is the town named after?                            ← the ambiguous question
assistant:  Which name are you curious about – "Ann Arbor" or the Ojibwa name "kaw-goosh-kaw-nick"?

  branch 1   user:      I was asking about Ann Arbor.
             assistant: Ann Arbor was named for the founders' wives, both named Ann, and the Bur Oak trees in the area.
  branch 2   user:      The Ojibwa name, kaw-goosh-kaw-nick.
             assistant: The native name kaw-goosh-kaw-nick came from the sound of John Allen's sawmill.
```

## The final dataset

The dataset generated with this pipeline is on Hugging Face:
[huggingface.co/datasets/Gabbar365/ClarifiGraph](https://huggingface.co/datasets/Gabbar365/ClarifiGraph).

- **Stories:** the first 400 ids of `data/dataset-prep/non-temporal_curation/kept_ids.txt`.
- **Models:** Stage 1 `qwen/qwen3.7-max`; Stage 2 DeepSeek V4 Pro (through OpenRouter, routed to
  the DeepSeek provider), with `--prior-turns 2`.
- **Contents:** the graphs of all 400 stories (`kg/coqa_abg_kg.json`) and every Stage 2 output
  folder. The final dataset (`collapsed_datasets/`) has 849 records over 314 stories, with 2,062
  branches.
- **License:** each story and the files made from it follow the license of the story's CoQA
  source. See the dataset's `LICENSE.md`.

Its folders have the same names as a pipeline run's `outputs/` folders. To use it in place of your
own run (the Phase 2 data builders need this), download it into `outputs/` at the repo root:

```bash
hf download Gabbar365/ClarifiGraph --repo-type dataset --local-dir outputs
```

A run of the pipeline writes the same format to
`outputs/collapsed_datasets/collapsed_dataset_<story_id>.json` — a list of records, one per
ambiguous relation of the story:

| Field | What it holds |
|---|---|
| `story_id` | The story. |
| `target_relation` | The graph relation that is ambiguous, e.g. `NAMED_AFTER`. |
| `ambiguous` | `true` for every record kept in the final dataset. |
| `ambiguous_user_question` | The user's opening question, ambiguous between the branches. |
| `clarification_question` | The assistant's question asking which one is meant. |
| `branches` | One entry per option, below. |

Each branch:

| Field | What it holds |
|---|---|
| `reply` | The user's answer to the clarification question. |
| `ambiguous` | `false` if this reply settles it. `true` if the reply is still ambiguous and the dialogue asks again (multi-hop): the branch then holds its own `clarification_question` and nested `branches` instead of a `final_answer`. |
| `final_answer` | The assistant's answer for this option. |
| `prior_turns` | The turns before the opening question, as `[{"speaker": "user" / "assistant", "text": …}]` — identical across a record's branches. |

The same dialogues as trees, and as ASCII drawings, are in `outputs/collapsed_ambiguity_trees/` and
`outputs/collapsed_tree_visualizations/`.
