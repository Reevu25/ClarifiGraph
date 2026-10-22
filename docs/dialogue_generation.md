# Stage 2 — dialogue generation

Finds ambiguous relations in each story's knowledge graph and turns them into multi-turn
clarification dialogues. Code: `src/dialogue_generation/`. How it fits with Stage 1:
`overview.md`.

## Options

`src/dialogue_generation/run_kg_pipeline_v2.py`. Through the runner, put these in
`--stage2-args`; the runner sets `--graph` itself, and `--story-ids` has its own runner flag.

| Flag | Default | What it does |
|---|---|---|
| `--graph` | `outputs/kg/coqa_abg_kg.json` | Knowledge-graph file from Stage 1. |
| `--story-ids` | all stories in the graph | Comma-separated ids to process. |
| `--coqa-path` | `data/external/coqa-train-v1.0.json` | CoQA file the story text is read from (Step 0). |
| `--prior-turns` | `2` | K unambiguous Q/A turns placed before the ambiguous one (Step 2a). `0` = the ambiguous turn comes first. |
| `--skip-step1` … `--skip-step4` | off | Skip that step. |
| `--dotenv-path` | `.env` in the current folder, then the repo root | Read keys from this `.env` file instead. |
| `--gemini-api-key` | from `.env` | Gemini key (first backend). |
| `--model-flash` | `gemini-3-flash-preview` | Gemini model for Step 2. |
| `--model-pro` | `gemini-3.1-pro-preview` | Gemini model for Steps 3–4. |
| `--groq-api-key` | from `.env` | GROQ key (second backend). |
| `--groq-model` | `openai/gpt-oss-120b` (or `GROQ_MODEL` in `.env`) | GROQ model. |
| `--openrouter-api-key` | from `.env` | OpenRouter key (last backend). Passing it skips GROQ. |
| `--openrouter-model` | `nvidia/nemotron-3-super-120b-a12b:free` (or `OPENROUTER_MODEL`) | OpenRouter model. |
| `--model` | none | Shorthand: `openrouter/<model-id>` sets the OpenRouter model for all steps and skips GROQ (Gemini is still tried first). |
| `--openrouter-provider` | none | Send OpenRouter requests only to this upstream provider (e.g. `deepseek`; comma-separated for several). Gemini and GROQ are skipped entirely. |

Example — it runs as a module, from `src/`:

```bash
cd src
python -m dialogue_generation.run_kg_pipeline_v2 --story-ids id1,id2
python -m dialogue_generation.run_kg_pipeline_v2 --model openrouter/deepseek/deepseek-v4-pro --openrouter-provider deepseek
```

**Notes:**
- **LLM backends** are tried in order Gemini → GROQ → OpenRouter, each when the one before fails
  or has no key. Keys are looked up in this order: the flag, `<NAME>_1`, `<NAME>_2`, … in the
  environment, a `<NAME>S={ … }` block in `.env`, then `<NAME>` (e.g. `GROQ_API_KEY`). Several
  keys are rotated on rate limits.
- **Resumes:** each step checks the structure of what it already wrote under `outputs/` and skips
  stories that are done. Changing `--prior-turns` re-runs Step 2. Changing the code (prompts,
  rules) is *not* detected — delete that step's output folders to re-run it.

## The steps

| Step | Input → output under `outputs/` | LLM? |
|---|---|---|
| 0 | CoQA story text → `stories/` | no |
| 1 | graph → `algo_ambiguity_tree/` | no |
| 2a + 2b | tree → `conversational_ambiguity_trees/`, `conversational_datasets/`, `tree_visualizations/` | yes (Flash) |
| 3 | dialogues → `postprocessed_ambiguity_trees/`, `postprocessed_datasets/`, `postprocessed_tree_visualizations/` | yes (Pro) |
| 4 | dialogues → `collapsed_ambiguity_trees/`, `collapsed_datasets/`, `collapsed_tree_visualizations/` — **the final dataset** | yes (Pro) |

Each step writes a tree per story (the structure), a flat dataset (one dialogue per branch, the
training format) and an ASCII drawing of the tree.

**Step 0 — story text.** Copies each story's text out of CoQA, so later prompts can show it.

**Step 1 — find ambiguities** (`kg_pipeline/step1_ambiguity_detection/`). A relation that several
different entities have in the graph is a candidate ambiguity: if two people both `WORKED_AS`
something, "What did he work as?" can't be answered without asking who. For each such relation
it builds a *disambiguation tree*: starting from the entities, at each point where paths split it
adds a clarification ("which one?"), until each branch reaches one answer. When the answers sit
further away in the graph, the clarification can take several turns (multi-hop). Graphs with
cycles get two guards so the walk can't loop: a path never revisits a node, and at most 3
clarification turns are asked before the remaining answers are given together. Afterwards each
option is relabelled with the entity that actually owns the answer, and options that end up
naming the same entity are merged.

**Step 2a — prior turns** (`kg_pipeline/step2a_prior_turns/`). Abg-CoQA's ambiguous questions
come mid-dialogue, so K ordinary question-answer turns are written first, from graph facts that
name none of the competing entities. Three checks keep them from giving the answer away: the facts
are chosen to avoid those entities, a name check on the written turns, and an LLM judge that asks
whether the turns already settle the ambiguity. If any check fails, that relation gets no prior
turns (K = 0).

**Step 2b — write the dialogue** (`kg_pipeline/step2_dialogue_generation/`). The LLM writes the
opening question, the clarification question, the user's reply and the final answer for every
branch of the tree. The opening question is written while seeing every branch's answer, so it is
one question that all branches genuinely answer and is ambiguous only about *which* entity is
meant. If all branches lead to the same answer, the relation isn't really ambiguous and is
dropped.

**Step 3 — make it natural** (`kg_pipeline/step3_postprocessing/`). The LLM rewrites the
template-like turns into natural conversation, keeping the tree exactly the same. If a rewrite
fails, the original turn is kept.

**Step 4 — remove false positives** (`kg_pipeline/step4_false_positive_collapse/`). The LLM
re-reads each ambiguity against the story. First it removes single options that are wrong: about
a different entity than named, a duplicate of another option, or not supported by the story.
Then it merges whole splits that are only a matter of granularity (a town vs a building in it).
If only one option is left, the relation is no longer ambiguous and is dropped.
