"""
JSON load / save / extraction utilities.

Shared across all pipeline modules that read or write JSON files.
"""

import json
import re
from pathlib import Path
from typing import Any, Dict


def load_json(path: Path) -> Any:
    """Load and return parsed JSON from a file."""
    with path.open("r", encoding="utf-8") as f:
        return json.load(f)


def save_json(data: Any, path: Path) -> None:
    """Save data as pretty-printed JSON to a file (creating parent dirs)."""
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=4, ensure_ascii=False)


def extract_json_from_response(text: str) -> Dict[str, Any]:
    """Extract a JSON object from an LLM response (handles ```json fences)."""
    fenced_pattern = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.IGNORECASE | re.DOTALL)
    blocks = fenced_pattern.findall(text)
    if blocks:
        for block in blocks:
            try:
                return json.loads(block)
            except json.JSONDecodeError:
                continue

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        try:
            return json.loads(text[start : end + 1])
        except json.JSONDecodeError:
            pass

    raise ValueError(f"Could not extract JSON from LLM response:\n{text[:500]}")


def extract_json_blocks(text: str):
    """Extract all fenced JSON blocks (objects or arrays) from text."""
    fenced_pattern = re.compile(r"```(?:json)?\s*(\{.*?\})\s*```", re.IGNORECASE | re.DOTALL)
    blocks = [match.strip() for match in fenced_pattern.findall(text)]
    if blocks:
        return blocks

    fenced_array = re.compile(r"```(?:json)?\s*(\[.*?\])\s*```", re.IGNORECASE | re.DOTALL)
    array_blocks = [m.strip() for m in fenced_array.findall(text)]
    if array_blocks:
        return array_blocks

    start = text.find("{")
    end = text.rfind("}")
    if start != -1 and end != -1 and end > start:
        return [text[start : end + 1].strip()]

    start = text.find("[")
    end = text.rfind("]")
    if start != -1 and end != -1 and end > start:
        return [text[start : end + 1].strip()]

    return []


def parse_first_json_object(text: str) -> Dict[str, Any]:
    """Parse the first JSON object from text."""
    blocks = extract_json_blocks(text)
    for block in blocks:
        try:
            result = json.loads(block)
            if isinstance(result, dict):
                return result
        except json.JSONDecodeError:
            continue
    raise ValueError(f"Could not parse a JSON object from model response: {text[:300]}")


def parse_first_json(text: str) -> Any:
    """Parse the first JSON object or array from text."""
    blocks = extract_json_blocks(text)
    for block in blocks:
        try:
            return json.loads(block)
        except json.JSONDecodeError:
            continue
    raise ValueError(f"Could not parse JSON from model response: {text[:300]}")
