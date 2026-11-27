"""
Configuration — all secrets and tunables are read from environment variables.

Copy `.env.example` to `.env` and fill in your values, or export the variables in
your shell. `load_dotenv()` picks up a `.env` file in the project root automatically.

Required:
    OPENROUTER_API_KEY   — your OpenRouter API key
    NEO4J_URI            — e.g. neo4j+s://xxxx.databases.neo4j.io
    NEO4J_USERNAME       — usually "neo4j"
    NEO4J_PASSWORD       — your Neo4j password

Optional (have sensible defaults; set them in .env. Only MODEL and FREE also have CLI flags):
    MODEL                — OpenRouter model id (default: qwen/qwen3.7-max)
    FREE                 — "1"/"true" to use the model's free tier (default: false)
    ENTITY_SIM_THRESHOLD       — S-BERT cosine threshold for entity merge (default: 0.55)
    RELATION_SIM_THRESHOLD     — S-BERT cosine threshold for relation merge (default: 0.55)
    EMBEDDING_MODEL      — sentence-transformers model (default: all-MiniLM-L6-v2)
"""

import os

try:
    from dotenv import load_dotenv
    load_dotenv()
except ImportError:
    # python-dotenv is optional; env vars can be set by the shell instead.
    pass


def _get_bool(name: str, default: bool = False) -> bool:
    val = os.getenv(name)
    if val is None:
        return default
    return val.strip().lower() in ("1", "true", "yes", "on")


# ── Secrets ───────────────────────────────────────────────────────────────────
OPENROUTER_API_KEY = os.getenv("OPENROUTER_API_KEY", "")
NEO4J_URI = os.getenv("NEO4J_URI", "")
NEO4J_USERNAME = os.getenv("NEO4J_USERNAME", "neo4j")
NEO4J_PASSWORD = os.getenv("NEO4J_PASSWORD", "")

# ── Model / tunables ──────────────────────────────────────────────────────────
MODEL = os.getenv("MODEL", "qwen/qwen3.7-max")
FREE = _get_bool("FREE", False)
ENTITY_SIM_THRESHOLD = float(os.getenv("ENTITY_SIM_THRESHOLD", "0.55"))
RELATION_SIM_THRESHOLD = float(os.getenv("RELATION_SIM_THRESHOLD", "0.55"))
EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "all-MiniLM-L6-v2")


def validate() -> None:
    """Raise a clear error if any required credential is missing."""
    missing = [
        name
        for name, value in (
            ("OPENROUTER_API_KEY", OPENROUTER_API_KEY),
            ("NEO4J_URI", NEO4J_URI),
            ("NEO4J_USERNAME", NEO4J_USERNAME),
            ("NEO4J_PASSWORD", NEO4J_PASSWORD),
        )
        if not value
    ]
    if missing:
        raise EnvironmentError(
            "Missing required environment variable(s): "
            + ", ".join(missing)
            + ".\nSet them in a .env file (see .env.example) or export them in your shell."
        )
