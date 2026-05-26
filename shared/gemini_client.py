"""
Gemini API client — model configuration, response parsing, and optional
Groq fallback.

Shared by: gemini_story_helper (Step 2), postprocess (Step 3),
collapse_false_positives (Step 4).
"""

import importlib
from typing import Any, List, Optional


def configure_gemini_model(api_key: str, model_name: str) -> Any:
    """Configure and return a Gemini GenerativeModel instance."""
    genai = importlib.import_module("google.generativeai")
    genai.configure(api_key=api_key)
    safety_settings = [
        {"category": "HARM_CATEGORY_HARASSMENT", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_HATE_SPEECH", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_SEXUALLY_EXPLICIT", "threshold": "BLOCK_NONE"},
        {"category": "HARM_CATEGORY_DANGEROUS_CONTENT", "threshold": "BLOCK_NONE"},
    ]
    return genai.GenerativeModel(
        model_name=model_name,
        safety_settings=safety_settings,
    )


def gemini_response_to_text(response: Any) -> str:
    """Extract text from a Gemini API response object."""
    text = getattr(response, "text", None)
    if text:
        return text.strip()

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

    raise ValueError("Gemini response did not contain text output.")


class _TextResponse:
    """Minimal response shim for fallback providers that return plain text."""

    def __init__(self, text: str) -> None:
        self.text = text


class GeminiGroqFallbackClient:
    """Gemini-first text generation with optional automatic Groq fallback."""

    def __init__(
        self,
        gemini_model: Optional[Any],
        gemini_model_name: str,
        groq_api_keys: Optional[List[str]] = None,
        groq_models: Optional[List[str]] = None,
        verbose: bool = True,
        prompts_log_path: Optional[str] = None,
        gemini_init_error: Optional[Exception] = None,
    ) -> None:
        groq_api_keys = [key.strip() for key in (groq_api_keys or []) if key and key.strip()]
        groq_models = [model.strip() for model in (groq_models or []) if model and model.strip()]

        self.gemini_model = gemini_model
        self.gemini_model_name = gemini_model_name
        self.gemini_init_error = gemini_init_error
        self.verbose = verbose
        self.groq_client = None
        if groq_api_keys and groq_models:
            from .groq_client import GroqLLMClient

            self.groq_client = GroqLLMClient(
                api_keys=groq_api_keys,
                models=groq_models,
                verbose=verbose,
                prompts_log_path=prompts_log_path,
            )

        if self.gemini_model is None and self.groq_client is None:
            if self.gemini_init_error is not None:
                raise RuntimeError(
                    "Gemini initialization failed and no GROQ fallback is configured."
                ) from self.gemini_init_error
            raise ValueError("No Gemini model or GROQ fallback client is configured.")

    def _log(self, message: str, verbose: bool) -> None:
        if verbose:
            print(message, flush=True)

    def generate_text(self, prompt: str, label: str = "", verbose: Optional[bool] = None) -> str:
        """Generate text, trying Gemini first and falling back to GROQ on failure."""
        effective_verbose = self.verbose if verbose is None else verbose

        if self.gemini_model is not None:
            if label:
                self._log(f"  [LLM] {label} [Gemini: {self.gemini_model_name}]", effective_verbose)
            try:
                response = self.gemini_model.generate_content(prompt)
                text = gemini_response_to_text(response)
                self._log(f"  [LLM] Response received ({len(text)} chars)", effective_verbose)
                return text
            except Exception as exc:
                if self.groq_client is None:
                    raise
                request_label = label or "request"
                self._log(
                    f"  [LLM] Gemini failed for {request_label}: {exc}",
                    effective_verbose,
                )
                self._log("  [LLM] Falling back to GROQ", effective_verbose)
        elif self.gemini_init_error is not None:
            self._log(
                f"  [LLM] Gemini unavailable during setup: {self.gemini_init_error}",
                effective_verbose,
            )

        if self.groq_client is None:
            if self.gemini_init_error is not None:
                raise RuntimeError(
                    "Gemini is unavailable and no GROQ fallback is configured."
                ) from self.gemini_init_error
            raise RuntimeError("Gemini request failed and no GROQ fallback is configured.")

        if label:
            self._log(f"  [LLM] {label} [GROQ fallback]", effective_verbose)
        return self.groq_client.call(prompt)

    def generate_content(self, prompt: str) -> Any:
        """Compatibility shim for call sites that expect a `.generate_content()` API."""
        return _TextResponse(self.generate_text(prompt, verbose=False))


def build_gemini_groq_fallback_client(
    gemini_api_key: Optional[str],
    gemini_model_name: str,
    groq_api_keys: Optional[List[str]] = None,
    groq_models: Optional[List[str]] = None,
    verbose: bool = True,
    prompts_log_path: Optional[str] = None,
) -> GeminiGroqFallbackClient:
    """Build a Gemini-first client with optional automatic GROQ fallback."""
    gemini_model = None
    gemini_init_error: Optional[Exception] = None

    if gemini_api_key:
        try:
            gemini_model = configure_gemini_model(gemini_api_key, gemini_model_name)
        except Exception as exc:
            gemini_init_error = exc

    return GeminiGroqFallbackClient(
        gemini_model=gemini_model,
        gemini_model_name=gemini_model_name,
        groq_api_keys=groq_api_keys,
        groq_models=groq_models,
        verbose=verbose,
        prompts_log_path=prompts_log_path,
        gemini_init_error=gemini_init_error,
    )


def gemini_llm_call(model: Any, prompt: str, label: str = "", verbose: bool = True) -> str:
    """Send a prompt to a Gemini model and return the text response."""
    if hasattr(model, "generate_text"):
        return model.generate_text(prompt, label=label, verbose=verbose)

    if verbose:
        print(f"  [LLM] {label}", flush=True)
    response = model.generate_content(prompt)
    text = gemini_response_to_text(response)
    if verbose:
        print(f"  [LLM] Response received ({len(text)} chars)", flush=True)
    return text
