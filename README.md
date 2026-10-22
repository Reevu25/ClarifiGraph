# ClarifiGraph

Generates multi-turn **ambiguity-clarification dialogues** from stories, using a knowledge graph
to find what is ambiguous — and evaluates how good and how useful those dialogues are.

## The problem

In conversational question answering, a user's question is sometimes ambiguous: it fits more than
one person or thing in the story. A good assistant should notice this and ask which one is meant,
instead of guessing. To train and test that behaviour you need dialogues that contain such
clarifications. The human-annotated dataset for this, Abg-CoQA, is small, and making more by hand
is slow and costly.

## The approach

ClarifiGraph builds these dialogues automatically from CoQA stories, in two stages:

1. **KG extraction** — an LLM turns each story into a knowledge graph of
   (subject, relation, object) triples.
2. **Dialogue generation** — a relation that several different entities share in the graph is a
   candidate ambiguity (two people both *worked as* something: "What did he work as?"). For each
   one, the pipeline builds a clarification tree, has an LLM write the dialogue, rewrites it to
   sound natural, and drops ambiguities that turn out to be false.

The ambiguity comes from the graph, not from human annotation, so the output scales with the
number of stories you run.

## How we evaluate it

- **Phase 1 — quality.** Two humans and an LLM judge rate a sample of generated dialogues on a
  rubric; we measure how much they agree.
- **Phase 2 — usefulness.** A ModernBERT ambiguity detector is trained on our dialogues and,
  separately, on real Abg-CoQA dialogues; both are tested on real Abg-CoQA.

## Repository map

```
src/                     pipeline code
  kg_extraction/           Stage 1: story -> knowledge graph
  dialogue_generation/     Stage 2: knowledge graph -> clarification dialogues
docs/                    pipeline docs (start with overview.md)
data/                    pipeline input
  external/                downloaded datasets (not committed)
  dataset-prep/            how our input stories were built and curated
evaluation/              judging the pipeline's output
  phase1/                  quality: human + LLM-judge rating
  phase2/                  usefulness: ModernBERT ambiguity detection
```

Every folder has a `README.md` that lists what is in it.

## Setup

1. `pip install -r requirements.txt`
2. Copy `.env.example` to `.env` (repo root) and fill in the keys for the stages you run — Stage 1
   needs `OPENROUTER_API_KEY` + the Neo4j credentials; Stage 2 needs `GEMINI_API_KEY` /
   `GROQ_API_KEY` (OpenRouter is its last fallback).
3. Download the datasets into `data/external/` — see `data/external/README.md`.
4. Build the input stories file: `python data/dataset-prep/dataset-builder/build_abg_dataset.py`
   (or try the pipeline first on `data/example_input_stories.json`).

## Running the pipeline

`src/run_pipeline.py` runs Stage 1 then Stage 2 in one call, passing Stage 1's knowledge graph
straight to Stage 2's `--graph`. Neither stage's own script is changed by this: both keep their
full CLI and can resume, and any flag the runner doesn't expose can be passed through.

```bash
# both stages, defaults
python src/run_pipeline.py

# try it on the 3 example stories
python src/run_pipeline.py --input data/example_input_stories.json

# pass stage-specific flags through (quoted, one string each)
python src/run_pipeline.py --stage1-args "--limit 50 --model qwen/qwen3.7-max"
python src/run_pipeline.py --stage2-args "--prior-turns 2 --skip-step4"

# only one stage
python src/run_pipeline.py --skip-stage1        # graph already extracted
python src/run_pipeline.py --skip-stage2        # extraction only

# limit Stage 2 to some stories
python src/run_pipeline.py --story-ids id1,id2

# print both commands without running them
python src/run_pipeline.py --dry-run --stage1-args "--limit 5"
```

**Options:**

| Flag | Default | What it does |
|---|---|---|
| `--input` | `data/dataset-prep/dataset-builder/coqa_abg_ambiguous_stories.json` | Stage 1's stories file |
| `--output-dir` | `outputs/kg` | Stage 1's output folder — Stage 2 reads `<this>/coqa_abg_kg.json` as its `--graph` |
| `--story-ids` | *(none — every story in the graph)* | comma-separated, passed to Stage 2 only |
| `--skip-stage1` | off | skip Stage 1 |
| `--skip-stage2` | off | skip Stage 2 |
| `--dry-run` | off | print both full commands, run neither |
| `--stage1-args` | `""` | extra flags for `src/kg_extraction/run.py` (`--model`, `--free`, `--ids-file`, `--limit`, `--seed`, `--sleep`, `--visualize`, …) |
| `--stage2-args` | `""` | extra flags for `src/dialogue_generation/run_kg_pipeline_v2.py` (`--openrouter-provider`, `--prior-turns`, `--skip-step1..4`, `--dotenv-path`, …) |

**Notes:**
- Both stages resume — re-running the same command skips work already done (Stage 1 skips story
  ids already in its output file; each Stage 2 step checks what is already on disk).
- `--output-dir` is shared by both stages on purpose: it is how the graph is handed over. Don't
  set Stage 2's own `--graph` in `--stage2-args` unless you mean to override that.
- Stage 2 uses relative imports, so it runs as `python -m dialogue_generation.run_kg_pipeline_v2`
  from `src/`. The runner does this; it only matters if you run Stage 2 by hand.
- All output goes to `outputs/` at the repo root (gitignored). The final dialogues are in
  `outputs/collapsed_datasets/`. What each step writes: `docs/overview.md`.
