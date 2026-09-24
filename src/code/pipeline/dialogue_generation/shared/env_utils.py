"""
Environment and API key utilities.

Provides dotenv file loading and API key resolution for Gemini and GROQ,
eliminating the duplication that existed across multiple scripts.
"""

import os
import re
from pathlib import Path
from typing import List, Optional

from ..config import ENV_SEARCH_PATHS


def load_dotenv_file(dotenv_path: Path) -> None:
    """Load key=value pairs from a .env file into os.environ (if not already set)."""
    if not dotenv_path.exists():
        return

    for raw_line in dotenv_path.read_text(encoding="utf-8").splitlines():
        line = raw_line.strip()
        if not line or line.startswith("#") or "=" not in line:
            continue

        key, value = line.split("=", 1)
        key = key.strip()
        value = value.strip().strip('"').strip("'")

        if key and key not in os.environ:
            os.environ[key] = value


def resolve_gemini_api_key(
    gemini_api_key: Optional[str] = None,
    dotenv_path: Optional[str] = None,
) -> str:
    """Resolve a single Gemini API key (first key from the list)."""
    return resolve_gemini_api_keys(gemini_api_key=gemini_api_key, dotenv_path=dotenv_path)[0]


def resolve_gemini_api_keys(
    gemini_api_key: Optional[str] = None,
    dotenv_path: Optional[str] = None,
) -> List[str]:
    """Resolve one or more Gemini API keys from explicit value, env vars, or .env files."""
    explicit_key = (gemini_api_key or "").strip()
    if explicit_key:
        return [explicit_key]

    candidates: List[Path] = []
    if dotenv_path:
        candidates.append(Path(dotenv_path))
    else:
        candidates.extend([Path.cwd() / ".env"] + list(ENV_SEARCH_PATHS))

    for candidate in candidates:
        load_dotenv_file(candidate)

    env_keys: List[str] = []
    env_keys.extend(parse_api_key_list(os.getenv("GEMINI_API_KEYS", "")))

    indexed_key_names = sorted(
        [name for name in os.environ.keys() if re.fullmatch(r"GEMINI_API_KEY_\d+", name)],
        key=lambda item: int(item.rsplit("_", 1)[1]),
    )
    for key_name in indexed_key_names:
        candidate_val = os.getenv(key_name, "").strip()
        if candidate_val:
            env_keys.append(candidate_val)

    for candidate_path in candidates:
        env_keys.extend(read_multiline_env_values(candidate_path, "GEMINI_API_KEYS"))

    if not env_keys:
        primary_key = os.getenv("GEMINI_API_KEY", "").strip()
        if primary_key:
            env_keys.append(primary_key)

    unique_keys = list(dict.fromkeys(env_keys))
    if unique_keys:
        return unique_keys

    searched = ", ".join(str(path) for path in candidates) if candidates else "none"
    raise ValueError(
        "Gemini API key not found. Provide 'gemini_api_key' directly, set GEMINI_API_KEY in environment, "
        "or define keys in .env as GEMINI_API_KEY_1, GEMINI_API_KEY_2, ... "
        f"or GEMINI_API_KEYS={{...}}. Searched: {searched}"
    )


# ── GROQ key utilities (used by LLM baselines) ──────────────────────────────

def parse_api_key_list(raw_value: str) -> List[str]:
    """Parse a comma/newline-separated list of API keys, stripping brackets."""
    value = (raw_value or "").strip()
    if not value:
        return []

    if (value.startswith("{") and value.endswith("}")) or (value.startswith("[") and value.endswith("]")):
        value = value[1:-1]

    keys: List[str] = []
    for token in re.split(r"[,\n\r]+", value):
        candidate = token.strip().strip('"').strip("'").strip("{}[]").strip()
        if not candidate:
            continue
        if candidate in {"{", "}", "[", "]"}:
            continue
        if candidate.startswith("#"):
            continue
        keys.append(candidate)
    return keys


def read_multiline_env_values(dotenv_path: Path, variable_name: str) -> List[str]:
    """Read a multiline env variable (e.g., GROQ_API_KEYS={...}) from a .env file."""
    if not dotenv_path.exists():
        return []

    lines = dotenv_path.read_text(encoding="utf-8").splitlines()
    extracted: List[str] = []
    line_index = 0

    while line_index < len(lines):
        stripped = lines[line_index].strip()
        if not stripped or stripped.startswith("#") or "=" not in stripped:
            line_index += 1
            continue

        name, rhs = stripped.split("=", 1)
        if name.strip() != variable_name:
            line_index += 1
            continue

        value = rhs.strip()
        if value.startswith("{") and "}" not in value:
            collected = [value]
            line_index += 1
            while line_index < len(lines):
                next_line = lines[line_index].strip()
                collected.append(next_line)
                if "}" in next_line:
                    break
                line_index += 1
            value = "\n".join(collected)
        elif value.startswith("[") and "]" not in value:
            collected = [value]
            line_index += 1
            while line_index < len(lines):
                next_line = lines[line_index].strip()
                collected.append(next_line)
                if "]" in next_line:
                    break
                line_index += 1
            value = "\n".join(collected)

        extracted.extend(parse_api_key_list(value))
        line_index += 1

    return extracted


def resolve_groq_api_keys(
    groq_api_key: Optional[str] = None,
    dotenv_path: Optional[str] = None,
) -> List[str]:
    """Resolve one or more GROQ API keys from explicit value, env vars, or .env files."""
    explicit_key = (groq_api_key or "").strip()
    if explicit_key:
        return [explicit_key]

    candidates: List[Path] = []
    if dotenv_path:
        candidates.append(Path(dotenv_path))
    else:
        candidates.extend([Path.cwd() / ".env"] + list(ENV_SEARCH_PATHS))

    for candidate in candidates:
        load_dotenv_file(candidate)

    env_keys: List[str] = []
    env_keys.extend(parse_api_key_list(os.getenv("GROQ_API_KEYS", "")))

    indexed_key_names = sorted(
        [name for name in os.environ.keys() if re.fullmatch(r"GROQ_API_KEY_\d+", name)],
        key=lambda item: int(item.rsplit("_", 1)[1]),
    )
    for key_name in indexed_key_names:
        candidate_val = os.getenv(key_name, "").strip()
        if candidate_val:
            env_keys.append(candidate_val)

    for candidate_path in candidates:
        env_keys.extend(read_multiline_env_values(candidate_path, "GROQ_API_KEYS"))

    if not env_keys:
        primary_key = os.getenv("GROQ_API_KEY", "").strip()
        if primary_key:
            env_keys.append(primary_key)

    unique_keys = list(dict.fromkeys(env_keys))
    if unique_keys:
        return unique_keys

    searched = ", ".join(str(path) for path in candidates) if candidates else "none"
    raise ValueError(
        "GROQ API key not found. Provide --groq-api-key, set GROQ_API_KEY, "
        "or define keys in .env as GROQ_API_KEY_1, GROQ_API_KEY_2, ... "
        f"or GROQ_API_KEYS={{...}}. Searched: {searched}"
    )


def resolve_groq_model_candidates(
    cli_model: Optional[str] = None,
    dotenv_path: Optional[str] = None,
    default_models: Optional[List[str]] = None,
) -> List[str]:
    """Resolve GROQ model list from CLI arg, env vars, or .env files."""
    from ..config import DEFAULT_GROQ_MODELS

    if default_models is None:
        default_models = DEFAULT_GROQ_MODELS

    candidates: List[Path] = []
    if dotenv_path:
        candidates.append(Path(dotenv_path))
    else:
        candidates.extend([Path.cwd() / ".env"] + list(ENV_SEARCH_PATHS))

    for candidate in candidates:
        load_dotenv_file(candidate)

    model_candidates: List[str] = []
    explicit_model = (cli_model or "").strip()
    if explicit_model:
        model_candidates.append(explicit_model)

    model_candidates.extend([m.strip() for m in default_models if m and m.strip()])
    model_candidates.extend(parse_api_key_list(os.getenv("GROQ_MODELS", "")))

    indexed_model_names = sorted(
        [name for name in os.environ.keys() if re.fullmatch(r"GROQ_MODEL_\d+", name)],
        key=lambda item: int(item.rsplit("_", 1)[1]),
    )
    for model_name in indexed_model_names:
        candidate_val = os.getenv(model_name, "").strip()
        if candidate_val:
            model_candidates.append(candidate_val)

    for candidate_path in candidates:
        model_candidates.extend(read_multiline_env_values(candidate_path, "GROQ_MODELS"))

    single_model = os.getenv("GROQ_MODEL", "").strip()
    if single_model:
        model_candidates.append(single_model)

    unique_models = list(dict.fromkeys(model_candidates))
    if unique_models:
        return unique_models

    raise ValueError(
        "No models configured. Pass --model, or set GROQ_MODEL/GROQ_MODELS in environment."
    )
