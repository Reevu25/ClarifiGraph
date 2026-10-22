# src/dialogue_generation/

Stage 2: knowledge graph → clarification dialogues. Options, notes and how each step works:
`docs/dialogue_generation.md`.

| File / folder | What it is |
|---|---|
| `README.md` | This file. |
| `run_kg_pipeline_v2.py` | Entry point, run as a module from `src/`. Runs Steps 0–4 per story. Usually called by `src/run_pipeline.py`. |
| `config.py` | Paths (data, `outputs/`, `.env`) and default model names. |
| `__init__.py` | Package marker. |
| `kg_pipeline/` | One folder per step, below. |
| `shared/` | Code used by every step, below. |

`kg_pipeline/`:

| Folder | Step |
|---|---|
| `step1_ambiguity_detection/` | Step 1, no LLM — finds ambiguous relations, builds disambiguation trees (`algo.py`; `clarify_all_ambiguity.py` and `cyclic_kg_disambiguation.py` for multi-hop and cyclic graphs; `tree_collapse.py` merges converging branches). |
| `step2a_prior_turns/` | Step 2a — prior turns and the judge that checks they don't give the answer away. |
| `step2_dialogue_generation/` | Step 2b — writes the clarification dialogue for each tree branch. |
| `step3_postprocessing/` | Step 3 — rewrites turns to sound natural. |
| `step4_false_positive_collapse/` | Step 4 — removes false-positive ambiguities; the final dataset. |

`shared/`:

| Module | What it does |
|---|---|
| `gemini_client.py`, `groq_client.py`, `openrouter_client.py` | LLM clients (key rotation, rate-limit retry). Tried in that order. |
| `env_utils_v2.py` | Finds API keys and model names from flags, environment and `.env`. `env_utils.py` is the older version without OpenRouter. |
| `data_loader.py` | Loads CoQA and maps story ids. |
| `json_utils.py` | JSON load / save / pull JSON out of an LLM reply. |
| `tree_visualization.py` | Draws trees as the ASCII files in `outputs/*tree_visualizations/`. |
| `__init__.py` | Package marker. |
