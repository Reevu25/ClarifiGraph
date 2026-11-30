"""
Environment and API key utilities — v2 (adds OpenRouter support).

Provides dotenv file loading and API key resolution for Gemini, GROQ,
and OpenRouter, eliminating duplication across pipeline scripts.
"""

import os
import re
from pathlib import Path
from typing import List, Optional

from ..config import ENV_SEARCH_PATHS


def load_dotenv_file(dotenv_path: Path) -> None:
    """Load key=value pairs from a .env file into os.environ (if not already set).

    Handles multiline block values of the form:
        KEY={
          value1
          value2
        }
    The entire block is stored as-is so that read_multiline_env_values can parse it later.
    Single-line values with bare ``{`` (i.e. the opening brace of a multiline block) are
    NOT stored — only the collapsed block is stored once the closing ``}`` is found.
    """
    if not dotenv_path.exists():
        return

    lines = dotenv_path.read_text(encoding="utf-8").splitlines()
    line_index = 0

    while line_index < len(lines):
        raw_line = lines[line_index]
        line = raw_line.strip()
        line_index += 1

        if not line or line.startswith("#") or "=" not in line:
            continue

        key, rhs = line.split("=", 1)
        key = key.strip()
        rhs_stripped = rhs.strip()

        if not key:
            continue

        # Detect start of a multiline block: VALUE={  (no closing } on same line)
        if rhs_stripped.startswith("{") and "}" not in rhs_stripped:
            collected = [rhs_stripped]
            while line_index < len(lines):
                next_line = lines[line_index].strip()
                line_index += 1
                collected.append(next_line)
                if "}" in next_line:
                    break
            block_value = "\n".join(collected)
            if key not in os.environ:
                os.environ[key] = block_value
            continue

        # Detect start of a multiline block: VALUE=[  (no closing ] on same line)
        if rhs_stripped.startswith("[") and "]" not in rhs_stripped:
            collected = [rhs_stripped]
            while line_index < len(lines):
                next_line = lines[line_index].strip()
                line_index += 1
                collected.append(next_line)
                if "]" in next_line:
                    break
            block_value = "\n".join(collected)
            if key not in os.environ:
                os.environ[key] = block_value
            continue

        # Normal single-line value
        value = rhs_stripped.strip('"').strip("'")
        if key not in os.environ:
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


# ── GROQ key utilities ────────────────────────────────────────────────────────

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

    # The default is used only when neither the flag nor the environment / .env names a model.
    if not model_candidates:
        model_candidates = [m.strip() for m in default_models if m and m.strip()]

    unique_models = list(dict.fromkeys(model_candidates))
    if unique_models:
        return unique_models

    raise ValueError(
        "No models configured. Pass --model, or set GROQ_MODEL/GROQ_MODELS in environment."
    )


# ── OpenRouter key/model utilities ────────────────────────────────────────────

def resolve_openrouter_api_keys(
    openrouter_api_key: Optional[str] = None,
    dotenv_path: Optional[str] = None,
) -> List[str]:
    """Resolve one or more OpenRouter API keys from explicit value, env vars, or .env files."""
    explicit_key = (openrouter_api_key or "").strip()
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
    env_keys.extend(parse_api_key_list(os.getenv("OPENROUTER_API_KEYS", "")))

    indexed_key_names = sorted(
        [name for name in os.environ.keys() if re.fullmatch(r"OPENROUTER_API_KEY_\d+", name)],
        key=lambda item: int(item.rsplit("_", 1)[1]),
    )
    for key_name in indexed_key_names:
        candidate_val = os.getenv(key_name, "").strip()
        if candidate_val:
            env_keys.append(candidate_val)

    for candidate_path in candidates:
        env_keys.extend(read_multiline_env_values(candidate_path, "OPENROUTER_API_KEYS"))
        env_keys.extend(read_multiline_env_values(candidate_path, "OPENROUTER_API_KEY"))

    if not env_keys:
        primary_key = parse_api_key_list(os.getenv("OPENROUTER_API_KEY", ""))
        env_keys.extend(primary_key)

    unique_keys = list(dict.fromkeys(env_keys))
    if unique_keys:
        return unique_keys

    searched = ", ".join(str(path) for path in candidates) if candidates else "none"
    raise ValueError(
        "OpenRouter API key not found. Provide --openrouter-api-key, set OPENROUTER_API_KEY, "
        "or define keys in .env as OPENROUTER_API_KEY_1, OPENROUTER_API_KEY_2, ... "
        f"or OPENROUTER_API_KEYS={{...}}. Searched: {searched}"
    )


def resolve_openrouter_model_candidates(
    cli_model: Optional[str] = None,
    dotenv_path: Optional[str] = None,
    default_models: Optional[List[str]] = None,
) -> List[str]:
    """Resolve OpenRouter model list from CLI arg, env vars, or .env files."""
    from ..config import DEFAULT_OPENROUTER_MODELS

    if default_models is None:
        default_models = DEFAULT_OPENROUTER_MODELS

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

    model_candidates.extend(parse_api_key_list(os.getenv("OPENROUTER_MODELS", "")))

    indexed_model_names = sorted(
        [name for name in os.environ.keys() if re.fullmatch(r"OPENROUTER_MODEL_\d+", name)],
        key=lambda item: int(item.rsplit("_", 1)[1]),
    )
    for model_name in indexed_model_names:
        candidate_val = os.getenv(model_name, "").strip()
        if candidate_val:
            model_candidates.append(candidate_val)

    for candidate_path in candidates:
        model_candidates.extend(read_multiline_env_values(candidate_path, "OPENROUTER_MODELS"))
        model_candidates.extend(read_multiline_env_values(candidate_path, "OPENROUTER_MODEL"))

    single_model = parse_api_key_list(os.getenv("OPENROUTER_MODEL", ""))
    model_candidates.extend(single_model)

    # Strip accidental "openrouter/" routing prefix that users sometimes copy
    # verbatim from CLI examples (e.g. "openrouter/nvidia/...") into .env files.
    # The OpenRouter HTTP client expects bare model IDs like "nvidia/...".
    model_candidates = [
        m[len("openrouter/"):] if m.startswith("openrouter/") else m
        for m in model_candidates
    ]

    # The default is used only when neither the flag nor the environment / .env names a model.
    if not model_candidates:
        model_candidates = [m.strip() for m in default_models if m and m.strip()]

    unique_models = list(dict.fromkeys(model_candidates))
    if unique_models:
        return unique_models

    raise ValueError(
        "No OpenRouter models configured. Pass --openrouter-model, or set "
        "OPENROUTER_MODEL/OPENROUTER_MODELS in environment."
    )
