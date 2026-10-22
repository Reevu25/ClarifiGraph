# src/dialogue_generation/

Stage 2: finds ambiguous relations in each story's knowledge graph and turns them into
multi-turn clarification dialogues. Run it as a module from `src/`
(`python -m dialogue_generation.run_kg_pipeline_v2 --graph <kg file>`); `src/run_pipeline.py`
does this for you. What each step does: `docs/overview.md`.

| File / folder | What it is |
|---|---|
| `README.md` | This file. |
| `run_kg_pipeline_v2.py` | Entry point. Runs Steps 0–4 per story, skipping work already in `outputs/`. `--help` lists every flag. |
| `config.py` | Paths (data, `outputs/`, `.env`) and default model names. |
| `__init__.py` | Package marker. |
| `kg_pipeline/` | One folder per step, below. |
| `shared/` | Code used by every step, below. |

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
