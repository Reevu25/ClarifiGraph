"""
GROQ API client — key rotation, rate-limit retry, response parsing.

Used by LLM baselines (Option A and Option B).
"""

import re
import time
from typing import Any, Dict, List, Optional


RATE_LIMIT_WAIT_SECONDS = 62.0
RATE_LIMIT_RETRIES_PER_KEY = 3
MAX_RATE_LIMIT_WAIT_SECONDS = 60

_GROQ_CLIENTS: Dict[str, Any] = {}


def get_groq_client(api_key: str) -> Any:
    """Get or create an OpenAI-compatible client for GROQ."""
    client = _GROQ_CLIENTS.get(api_key)
    if client is not None:
        return client

    from openai import OpenAI

    client = OpenAI(
        api_key=api_key,
        base_url="https://api.groq.com/openai/v1",
    )
    _GROQ_CLIENTS[api_key] = client
    return client


def groq_response_to_text(response: Any) -> str:
    """Extract text from a GROQ/OpenAI API response object."""
    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()
    if text is not None:
        nested_text = getattr(text, "text", None) or getattr(text, "value", None)
        if isinstance(nested_text, str) and nested_text.strip():
            return nested_text.strip()

    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()
    if output_text is not None:
        nested_output_text = getattr(output_text, "text", None) or getattr(output_text, "value", None)
        if isinstance(nested_output_text, str) and nested_output_text.strip():
            return nested_output_text.strip()

    candidates = getattr(response, "candidates", None) or []
    parts: List[str] = []
    for candidate in candidates:
        content = getattr(candidate, "content", None)
        if not content:
            continue
        for part in getattr(content, "parts", []) or []:
            piece = getattr(part, "text", None)
            if piece:
                parts.append(piece)

    joined = "".join(parts).strip()
    if joined:
        return joined

    output_items = getattr(response, "output", None) or []
    extracted_parts: List[str] = []
    for item in output_items:
        item_content = getattr(item, "content", None) or []
        for part in item_content:
            part_text = getattr(part, "text", None)
            if isinstance(part_text, str) and part_text.strip():
                extracted_parts.append(str(part_text))
                continue
            nested_part_text = getattr(part_text, "text", None) or getattr(part_text, "value", None)
            if isinstance(nested_part_text, str) and nested_part_text.strip():
                extracted_parts.append(nested_part_text)

    joined_output = "".join(extracted_parts).strip()
    if joined_output:
        return joined_output

    raise ValueError("GROQ response did not contain text output.")


def is_rate_limit_error(exc: Exception) -> bool:
    error_text = str(exc).lower()
    return "rate_limit_exceeded" in error_text or "rate limit" in error_text or "error code: 429" in error_text


def get_rate_limit_wait_seconds(exc: Exception) -> float:
    error_text = str(exc)
    match_hms = re.search(
        r"try again in\s*((?:(\d+)h)?(?:(\d+)m)?(?:(\d+(?:\.\d+)?)s)?)",
        error_text,
        re.IGNORECASE,
    )
    if match_hms:
        hours = float(match_hms.group(2) or 0)
        minutes = float(match_hms.group(3) or 0)
        seconds = float(match_hms.group(4) or 0)
        wait_from_message = (hours * 3600.0) + (minutes * 60.0) + seconds + 2.0
        return max(RATE_LIMIT_WAIT_SECONDS, wait_from_message)

    match_ms = re.search(r"try again in\s*([0-9]+(?:\.[0-9]+)?)\s*ms", error_text, re.IGNORECASE)
    if match_ms:
        wait_from_message = float(match_ms.group(1)) / 1000.0 + 2.0
        return max(RATE_LIMIT_WAIT_SECONDS, wait_from_message)

    match_s = re.search(r"try again in\s*([0-9]+(?:\.[0-9]+)?)\s*s", error_text, re.IGNORECASE)
    if match_s:
        wait_from_message = float(match_s.group(1)) + 2.0
        return max(RATE_LIMIT_WAIT_SECONDS, wait_from_message)

    return RATE_LIMIT_WAIT_SECONDS


def is_request_too_large_error(exc: Exception) -> bool:
    error_text = str(exc).lower()
    return (
        "request too large" in error_text
        or "error code: 413" in error_text
        or ("tokens per minute" in error_text and "requested" in error_text and "limit" in error_text)
    )


class GroqLLMClient:
    """Manages multiple GROQ API keys and models with automatic failover."""

    def __init__(
        self,
        api_keys: List[str],
        models: List[str],
        verbose: bool = True,
        prompts_log_path: Optional[str] = None,
    ) -> None:
        if not api_keys:
            raise ValueError("At least one GROQ API key is required.")
        if not models:
            raise ValueError("At least one model is required.")

        self.api_keys = [k.strip() for k in api_keys if k and k.strip()]
        self.models = [m.strip() for m in models if m and m.strip()]
        self.active_key_index = 0
        self.active_model_index = 0
        self.verbose = verbose
        self.call_count = 0
        self.prompts_log_path = prompts_log_path

    def _log(self, message: str) -> None:
        if self.verbose:
            print(message, flush=True)

    def call(self, prompt: str, model_name: Optional[str] = None) -> str:
        """Send a prompt to GROQ, with automatic key/model failover and rate-limit retry."""
        self.call_count += 1
        call_id = self.call_count

        last_error: Optional[Exception] = None
        total_keys = len(self.api_keys)
        preferred_models = [c for c in [model_name] + self.models if c and c.strip()]
        unique_models = list(dict.fromkeys(preferred_models))
        total_models = len(unique_models)

        for model_attempt in range(total_models):
            model_index = (self.active_model_index + model_attempt) % total_models
            selected_model = unique_models[model_index]

            for key_attempt in range(total_keys):
                key_index = (self.active_key_index + key_attempt) % total_keys
                api_key = self.api_keys[key_index]
                client = get_groq_client(api_key)

                rate_retry_count = 0
                while True:
                    self._log(
                        f"[LLM {call_id}] Sending request to model '{selected_model}' "
                        f"(key {key_index + 1}/{total_keys}, model {model_index + 1}/{total_models})"
                    )
                    try:
                        response = client.responses.create(
                            model=selected_model,
                            input=prompt,
                        )
                        content = groq_response_to_text(response)
                        self.active_key_index = key_index
                        self.active_model_index = model_index
                        self._log(f"[LLM {call_id}] Response received ({len(content)} chars)")

                        if self.prompts_log_path:
                            with open(self.prompts_log_path, "a", encoding="utf-8") as f:
                                f.write("--------------------------------------------------------------- QUESTION \n")
                                f.write(prompt + "\n\n")
                                f.write("--------------------------------------------------------------- ANSWER _ \n")
                                f.write(content + "\n\n")

                        return content
                    except Exception as exc:
                        last_error = exc
                        if is_request_too_large_error(exc):
                            self._log(
                                f"[LLM {call_id}] Prompt too large for model '{selected_model}'. "
                                "Trying next key/model."
                            )
                            break
                        if is_rate_limit_error(exc) and rate_retry_count < RATE_LIMIT_RETRIES_PER_KEY:
                            wait_seconds = get_rate_limit_wait_seconds(exc)
                            if wait_seconds > MAX_RATE_LIMIT_WAIT_SECONDS:
                                self._log(
                                    f"[LLM {call_id}] Rate-limit wait {wait_seconds:.1f}s exceeds threshold. "
                                    "Skipping to next key/model."
                                )
                                break
                            rate_retry_count += 1
                            self._log(
                                f"[LLM {call_id}] Rate-limited. Waiting {wait_seconds:.1f}s before retry."
                            )
                            time.sleep(wait_seconds)
                            continue

                        self._log(
                            f"[LLM {call_id}] Key {key_index + 1}/{total_keys} failed: {exc}. "
                            "Trying next key/model."
                        )
                        break

        raise RuntimeError(
            "All configured GROQ API keys/models failed for this request. "
            f"Last error: {last_error}"
        )
