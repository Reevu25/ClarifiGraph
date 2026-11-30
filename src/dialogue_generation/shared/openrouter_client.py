"""
OpenRouter API client — key rotation, rate-limit retry, response parsing.

Mirrors groq_client.py exactly in structure so it can be used as a
drop-in fallback wherever GroqLLMClient is used.

OpenRouter exposes an OpenAI-compatible REST API, so we reuse the
openai SDK pointed at https://openrouter.ai/api/v1.
"""

import re
import time
from typing import Any, Dict, List, Optional


RATE_LIMIT_WAIT_SECONDS = 62.0
RATE_LIMIT_RETRIES_PER_KEY = 3
MAX_RATE_LIMIT_WAIT_SECONDS = 120

# Free-tier endpoints occasionally return malformed/truncated JSON or hit
# transient network errors. Retry a few times before failing over to the next
# key/model.
TRANSIENT_RETRIES_PER_KEY = 3
TRANSIENT_RETRY_BASE_WAIT = 3.0

_OPENROUTER_CLIENTS: Dict[str, Any] = {}


def get_openrouter_client(api_key: str) -> Any:
    """Get or create an OpenAI-compatible client pointed at OpenRouter."""
    client = _OPENROUTER_CLIENTS.get(api_key)
    if client is not None:
        return client

    from openai import OpenAI

    client = OpenAI(
        api_key=api_key,
        base_url="https://openrouter.ai/api/v1",
    )
    _OPENROUTER_CLIENTS[api_key] = client
    return client


def openrouter_response_to_text(response: Any) -> str:
    """Extract text from an OpenRouter/OpenAI API response object."""
    # openai SDK: response.choices[0].message.content  (chat completions)
    choices = getattr(response, "choices", None) or []
    for choice in choices:
        message = getattr(choice, "message", None)
        if message is not None:
            content = getattr(message, "content", None)
            if isinstance(content, str) and content.strip():
                return content.strip()
        # delta path (streaming – not used here, but defensive)
        delta = getattr(choice, "delta", None)
        if delta is not None:
            content = getattr(delta, "content", None)
            if isinstance(content, str) and content.strip():
                return content.strip()
        # text path (legacy completions)
        text = getattr(choice, "text", None)
        if isinstance(text, str) and text.strip():
            return text.strip()

    # Fallback: top-level .text
    text = getattr(response, "text", None)
    if isinstance(text, str) and text.strip():
        return text.strip()

    # Fallback: output_text
    output_text = getattr(response, "output_text", None)
    if isinstance(output_text, str) and output_text.strip():
        return output_text.strip()

    raise ValueError("OpenRouter response did not contain text output.")


def is_rate_limit_error(exc: Exception) -> bool:
    error_text = str(exc).lower()
    return (
        "rate_limit_exceeded" in error_text
        or "rate limit" in error_text
        or "error code: 429" in error_text
        or "429" in error_text
    )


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


def is_transient_error(exc: Exception) -> bool:
    """Detect malformed/truncated JSON, partial reads, and short connection drops.

    Free-tier OpenRouter endpoints (especially ``:free`` Nemotron) occasionally
    stream a response that gets cut mid-JSON, which the OpenAI SDK surfaces as
    ``json.JSONDecodeError`` with messages like
    ``Expecting value: line N column 1 (char N)``. Connection-reset and
    incomplete-read errors are similar — retrying on the same key usually works.
    """
    text = str(exc).lower()
    if "expecting value" in text or "expecting property name" in text:
        return True
    if "json" in text and ("decode" in text or "parse" in text or "extra data" in text):
        return True
    if "incompleteread" in text or "chunked encoding" in text:
        return True
    if "connection reset" in text or "connection aborted" in text or "remote end closed" in text:
        return True
    if "read timed out" in text or "readtimeout" in text:
        return True
    return False


def is_request_too_large_error(exc: Exception) -> bool:
    error_text = str(exc).lower()
    return (
        "request too large" in error_text
        or "error code: 413" in error_text
        or ("tokens per minute" in error_text and "requested" in error_text and "limit" in error_text)
        or "context length" in error_text
        or "maximum context" in error_text
    )


class OpenRouterLLMClient:
    """Manages multiple OpenRouter API keys and models with automatic failover.

    Mirrors GroqLLMClient interface so it can be used wherever GroqLLMClient
    is accepted — same constructor signature, same `.call()` method.
    """

    def __init__(
        self,
        api_keys: List[str],
        models: List[str],
        verbose: bool = True,
        prompts_log_path: Optional[str] = None,
        providers: Optional[List[str]] = None,
    ) -> None:
        if not api_keys:
            raise ValueError("At least one OpenRouter API key is required.")
        if not models:
            raise ValueError("At least one model is required.")

        self.api_keys = [k.strip() for k in api_keys if k and k.strip()]
        self.models = [m.strip() for m in models if m and m.strip()]
        # When set, OpenRouter routes every request only to these upstream
        # providers (e.g. ["DeepSeek"]). Requests that the named provider(s)
        # cannot serve fail rather than silently falling back to another vendor.
        self.providers = [p.strip() for p in (providers or []) if p and p.strip()]
        self.active_key_index = 0
        self.active_model_index = 0
        self.verbose = verbose
        self.call_count = 0
        self.prompts_log_path = prompts_log_path

    def _log(self, message: str) -> None:
        if self.verbose:
            print(message, flush=True)

    def call(self, prompt: str, model_name: Optional[str] = None) -> str:
        """Send a prompt to OpenRouter with automatic key/model failover and rate-limit retry."""
        self.call_count += 1
        call_id = self.call_count

        last_error: Optional[Exception] = None
        total_keys = len(self.api_keys)
        def _clean_model(m: Optional[str]) -> Optional[str]:
            if not m:
                return m
            # OpenRouter model IDs must not include the "openrouter/" routing prefix
            return m.strip().removeprefix("openrouter/")

        preferred_models = [_clean_model(c) for c in [model_name] + self.models if c and c.strip()]
        unique_models = list(dict.fromkeys(preferred_models))
        total_models = len(unique_models)

        for model_attempt in range(total_models):
            model_index = (self.active_model_index + model_attempt) % total_models
            selected_model = unique_models[model_index]

            for key_attempt in range(total_keys):
                key_index = (self.active_key_index + key_attempt) % total_keys
                api_key = self.api_keys[key_index]
                client = get_openrouter_client(api_key)

                rate_retry_count = 0
                transient_retry_count = 0
                while True:
                    provider_note = (
                        f", provider={'+'.join(self.providers)}" if self.providers else ""
                    )
                    self._log(
                        f"[LLM {call_id}] Sending request to model '{selected_model}' via OpenRouter "
                        f"(key {key_index + 1}/{total_keys}, model {model_index + 1}/{total_models}{provider_note})"
                    )
                    try:
                        create_kwargs: Dict[str, Any] = {
                            "model": selected_model,
                            "messages": [{"role": "user", "content": prompt}],
                            "max_tokens": 8192,
                        }
                        if self.providers:
                            # OpenRouter provider routing: restrict to the named
                            # upstream provider(s). `allow_fallbacks=False` makes the
                            # request error out instead of falling back to another
                            # vendor when the named provider can't serve it.
                            create_kwargs["extra_body"] = {
                                "provider": {
                                    "only": self.providers,
                                    "allow_fallbacks": False,
                                }
                            }
                        response = client.chat.completions.create(**create_kwargs)
                        content = openrouter_response_to_text(response)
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
                        if is_transient_error(exc) and transient_retry_count < TRANSIENT_RETRIES_PER_KEY:
                            transient_retry_count += 1
                            wait_seconds = TRANSIENT_RETRY_BASE_WAIT * transient_retry_count
                            self._log(
                                f"[LLM {call_id}] Transient error ({type(exc).__name__}: {exc}). "
                                f"Retry {transient_retry_count}/{TRANSIENT_RETRIES_PER_KEY} "
                                f"in {wait_seconds:.1f}s."
                            )
                            time.sleep(wait_seconds)
                            continue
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
            "All configured OpenRouter API keys/models failed for this request. "
            f"Last error: {last_error}"
        )
