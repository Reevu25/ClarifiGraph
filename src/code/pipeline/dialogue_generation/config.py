"""
Central configuration — paths, model defaults, output directory layout.

All path constants are derived from the location of THIS file so the
package works regardless of where it is cloned or installed.
"""

from pathlib import Path


# ── Package root ─────────────────────────────────────────────────────────────
PIPELINE_ROOT = Path(__file__).resolve().parent
EXPERIMENTS_DIR = PIPELINE_ROOT.parent

# ── Data inputs ──────────────────────────────────────────────────────────────
# PIPELINE_ROOT is src/code/pipeline/dialogue_generation/; parents[2] climbs to src/.
DEFAULT_COQA_PATH = PIPELINE_ROOT.parents[2] / "data" / "external" / "coqa-train-v1.0.json"
DEFAULT_GRAPH_PATH = PIPELINE_ROOT / "AdjList_20.json"

# ── Output directories ──────────────────────────────────────────────────────
# Repo-root-relative, not PIPELINE_ROOT-relative: evaluation's build_*_pools.py scripts
# read this same outputs/ tree via REPO_ROOT / "outputs" -- they must resolve to the same
# directory. (Before the merge, dialogue_generation sat at/near repo root so the two
# happened to coincide; now that it's nested under src/code/pipeline/, they'd diverge
# unless OUTPUTS_DIR is anchored the same way.)
OUTPUTS_DIR = PIPELINE_ROOT.parents[3] / "outputs"

# KG pipeline outputs (Steps 1-4)
ALGO_TREE_DIR = OUTPUTS_DIR / "algo_ambiguity_tree"
CONVERSATIONAL_DATASETS_DIR = OUTPUTS_DIR / "conversational_datasets"
CONVERSATIONAL_TREES_DIR = OUTPUTS_DIR / "conversational_ambiguity_trees"
TREE_VISUALIZATIONS_DIR = OUTPUTS_DIR / "tree_visualizations"
POSTPROCESSED_TREES_DIR = OUTPUTS_DIR / "postprocessed_ambiguity_trees"
POSTPROCESSED_DATASETS_DIR = OUTPUTS_DIR / "postprocessed_datasets"
POSTPROCESSED_VIZ_DIR = OUTPUTS_DIR / "postprocessed_tree_visualizations"
COLLAPSED_TREES_DIR = OUTPUTS_DIR / "collapsed_ambiguity_trees"
COLLAPSED_DATASETS_DIR = OUTPUTS_DIR / "collapsed_datasets"
COLLAPSED_VIZ_DIR = OUTPUTS_DIR / "collapsed_tree_visualizations"

# LLM baseline outputs
LLM_TREES_DIR = OUTPUTS_DIR / "ambiguity_trees_llm"
LLM_VIZ_DIR = OUTPUTS_DIR / "tree_visualizations_llm"
LLM_DIRECT_TREES_DIR = OUTPUTS_DIR / "ambiguity_trees_llm_direct"
LLM_DIRECT_VIZ_DIR = OUTPUTS_DIR / "tree_visualizations_llm_direct"

# Evaluation
EVALUATION_DIR = OUTPUTS_DIR / "evaluation"

# Extracted stories
STORIES_DIR = OUTPUTS_DIR / "stories"

# Logs
LOGS_DIR = OUTPUTS_DIR / "logs"
PIPELINE_LOGS_DIR = OUTPUTS_DIR / "pipeline_logs"
LLM_ONLY_LOGS_DIR = OUTPUTS_DIR / "llm_only_logs"

# ── Model defaults ───────────────────────────────────────────────────────────
DEFAULT_GEMINI_FLASH_MODEL = "gemini-3-flash-preview"
DEFAULT_GEMINI_PRO_MODEL = "gemini-3.1-pro-preview"
DEFAULT_GROQ_MODELS = ["openai/gpt-oss-120b"]
DEFAULT_OPENROUTER_MODELS = ["nvidia/nemotron-3-super-120b-a12b:free"]

# ── .env search locations ────────────────────────────────────────────────────
# .env.example lives at the shared pipeline/ level (one up from PIPELINE_ROOT), not next
# to this file -- see src/code/pipeline/.env.example.
ENV_SEARCH_PATHS = [
    PIPELINE_ROOT.parent / ".env",
    PIPELINE_ROOT / ".env",
]


def ensure_output_dirs() -> None:
    """Create all output directories if they don't exist."""
    for directory in [
        ALGO_TREE_DIR,
        CONVERSATIONAL_DATASETS_DIR,
        CONVERSATIONAL_TREES_DIR,
        TREE_VISUALIZATIONS_DIR,
        POSTPROCESSED_TREES_DIR,
        POSTPROCESSED_DATASETS_DIR,
        POSTPROCESSED_VIZ_DIR,
        COLLAPSED_TREES_DIR,
        COLLAPSED_DATASETS_DIR,
        COLLAPSED_VIZ_DIR,
        LLM_TREES_DIR,
        LLM_VIZ_DIR,
        LLM_DIRECT_TREES_DIR,
        LLM_DIRECT_VIZ_DIR,
        EVALUATION_DIR,
        STORIES_DIR,
        LOGS_DIR,
        PIPELINE_LOGS_DIR,
        LLM_ONLY_LOGS_DIR,
    ]:
        directory.mkdir(parents=True, exist_ok=True)
