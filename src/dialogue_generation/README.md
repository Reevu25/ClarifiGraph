# src/dialogue_generation/

Stage 2: finds ambiguous relations in each story's knowledge graph and turns them into
multi-turn clarification dialogues. Run it as a module from `src/`
(`python -m dialogue_generation.run_kg_pipeline_v2 --graph <kg file>`); `src/run_pipeline.py`
does this for you. What each step does: `docs/overview.md`.

| File / folder | What it is |
|---|---|
| `README.md` | This file. |
| `run_kg_pipeline_v2.py` | Entry point. Runs Steps 0–4 per story, skipping work already in `outputs/`. Options below. |
| `config.py` | Paths (data, `outputs/`, `.env`) and default model names. |
| `__init__.py` | Package marker. |
| `kg_pipeline/` | One folder per step, below. |
| `shared/` | Code used by every step, below. |

## Running it on its own

From `src/` (it is run as a module):

```bash
cd src
python -m dialogue_generation.run_kg_pipeline_v2 --story-ids id1,id2
python -m dialogue_generation.run_kg_pipeline_v2 --model openrouter/deepseek/deepseek-v4-pro --openrouter-provider deepseek
```

Through the runner, put these flags in `--stage2-args` (the runner sets `--graph` itself, and
`--story-ids` has its own runner flag).

| Flag | Default | What it does |
|---|---|---|
| `--graph` | `outputs/kg/coqa_abg_kg.json` | Knowledge-graph file from Stage 1. |
| `--story-ids` | all stories in the graph | Comma-separated ids to process. |
| `--coqa-path` | `data/external/coqa-train-v1.0.json` | CoQA file the story text is read from (Step 0). |
| `--prior-turns` | `2` | K unambiguous Q/A turns placed before the ambiguous one (Step 2a). `0` = the ambiguous turn comes first. Changing K re-runs Step 2. |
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

Backend order: Gemini → GROQ → OpenRouter, each tried when the one before fails or has no key.
Keys are looked up in this order: the flag, `<NAME>_1`, `<NAME>_2`, … in the environment, a
`<NAME>S={ … }` block in `.env`, then `<NAME>` (e.g. `GROQ_API_KEY`).

`kg_pipeline/`:

| Folder | Step |
|---|---|
| `step1_ambiguity_detection/` | Step 1, no LLM — relations shared by several entities → disambiguation trees (`algo.py`; `clarify_all_ambiguity.py` and `cyclic_kg_disambiguation.py` handle multi-hop and cyclic graphs; `tree_collapse.py` merges converging branches). |
| `step2a_prior_turns/` | Step 2a — unambiguous turns placed before the ambiguous one, plus an LLM judge that checks they don't give the answer away. |
| `step2_dialogue_generation/` | Step 2b — LLM writes the clarification dialogue for each tree branch. |
| `step3_postprocessing/` | Step 3 — LLM rewrites turns to sound natural. |
| `step4_false_positive_collapse/` | Step 4 — LLM removes false-positive ambiguities; output is the final dataset. |

`shared/`:

| Module | What it does |
|---|---|
| `gemini_client.py`, `groq_client.py`, `openrouter_client.py` | LLM clients (key rotation, rate-limit retry). Tried in that order. |
| `env_utils_v2.py` | Finds API keys and model names from flags, environment and `.env`. `env_utils.py` is the older version without OpenRouter. |
| `data_loader.py` | Loads CoQA and maps story ids. |
| `json_utils.py` | JSON load / save / pull JSON out of an LLM reply. |
| `tree_visualization.py` | Renders trees as the ASCII files in `outputs/*tree_visualizations/`. |
| `__init__.py` | Package marker. |
