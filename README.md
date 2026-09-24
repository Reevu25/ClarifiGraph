# ClarifiGraph

KG-grounded synthesis of ambiguity-clarification dialogues, plus the ModernBERT ambiguity-detection
evaluation trained on it. Two pipeline stages that run one after another, and an evaluation stage
that consumes their output.

```
src/code/pipeline/kg_extraction/        Stage 1 — OIE -> knowledge graph
src/code/pipeline/dialogue_generation/  Stage 2 — KG -> clarification dialogues
src/code/evaluation/                    Stage 3 — ModernBERT training + evaluation
src/data/{external,interim,processed}/  datasets, by how derived (see guide/ once populated)
guide/, reference/                      narrative and technical docs (documentation pass pending)
results/                                fetched experiment output
```

Setup: `pip install -r src/code/pipeline/requirements.txt`, then copy
`src/code/pipeline/.env.example` to `.env` in the same folder and fill in the keys the stages
you're running need (see the file's comments — Stage 1 needs `OPENROUTER_API_KEY` + Neo4j creds,
Stage 2 needs `GEMINI_API_KEY`/`GROQ_API_KEY`).

## Running the pipeline

`src/code/pipeline/run_pipeline.py` runs Stage 1 then Stage 2 in one call, wiring Stage 1's KG
output straight into Stage 2's `--graph` — no manual copying of paths between two commands.
Neither stage's own script is changed by this: both keep their full CLI, idempotency, and
resumability, and anything this runner doesn't expose directly can be forwarded verbatim.

```bash
# both stages, defaults
python src/code/pipeline/run_pipeline.py

# forward stage-specific flags verbatim (quoted, as one string each)
python src/code/pipeline/run_pipeline.py --stage1-args "--limit 50 --model qwen/qwen3.7-max"
python src/code/pipeline/run_pipeline.py --stage2-args "--prior-turns 2 --skip-step4"

# only one stage
python src/code/pipeline/run_pipeline.py --skip-stage1        # graph already extracted
python src/code/pipeline/run_pipeline.py --skip-stage2         # extraction only

# restrict Stage 2 to specific stories
python src/code/pipeline/run_pipeline.py --story-ids id1,id2

# print both resolved commands without running either
python src/code/pipeline/run_pipeline.py --dry-run --stage1-args "--limit 5"
```

**Options:**

| Flag | Default | What it does |
|---|---|---|
| `--input` | `src/data/interim/coqa_abg_ambiguous_stories.json` | Stage 1's stories file |
| `--output-dir` | `outputs/kg` | Stage 1's KG output dir — Stage 2 reads `<this>/coqa_abg_kg.json` as its `--graph` |
| `--story-ids` | *(none — all stories in the graph)* | comma-separated, forwarded to Stage 2 only |
| `--skip-stage1` | off | skip Stage 1 |
| `--skip-stage2` | off | skip Stage 2 |
| `--dry-run` | off | print both fully-resolved commands, run neither |
| `--stage1-args` | `""` | extra args forwarded verbatim to `kg_extraction/run.py` (its full flag set: `--model`, `--free`, `--ids-file`, `--limit`, `--seed`, `--sleep`, `--visualize`, …) |
| `--stage2-args` | `""` | extra args forwarded verbatim to `dialogue_generation/run_kg_pipeline_v2.py` (its full flag set: `--openrouter-provider`, `--prior-turns`, `--skip-step1..4`, `--dotenv-path`, …) |

**Rules:**
- Both stages are independently resumable — re-running the same command skips work already done
  (Stage 1 skips story ids already in the output KG file; Stage 2's steps each have their own
  `_stepN_done` skip check). Safe to re-run after an interruption.
- `--output-dir` is shared between the two invocations for a reason: it's how the KG hand-off
  happens. Don't point `--stage2-args`'s own `--graph` at a different file unless you mean to
  override the hand-off.
- Stage 1 (`run.py`) is a plain script — invoked directly, no special working directory needed.
  Stage 2 (`run_kg_pipeline_v2.py`) uses relative imports and is invoked via
  `python -m dialogue_generation.run_kg_pipeline_v2` with `cwd` set to `src/code/pipeline/` — this
  is handled by the runner automatically; only matters if you're invoking it by hand instead.
- Full per-stage docs (design notes, the cyclic-graph robustness guards, the K-parameterised
  prior-turn extension, etc.) are pending a later documentation pass into `guide/`/`reference/` —
  not written yet.
