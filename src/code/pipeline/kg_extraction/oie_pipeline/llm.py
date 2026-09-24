"""
OpenRouter LLM adapter (implements neo4j_graphrag's LLMInterface).

Lifted from the notebook's "OpenRouter Adapter" cell. Provides both sync `invoke`
and async `ainvoke`, plus a `_clean` helper that strips ```json fences from output.
"""

import os
import re

from openai import OpenAI, AsyncOpenAI
from neo4j_graphrag.llm import LLMInterface, LLMResponse


class OpenRouterLLM(LLMInterface):
    _BASE_URL = "https://openrouter.ai/api/v1"

    def __init__(
        self,
        model_name: str = "deepseek/deepseek-chat-v3-0324",
        api_key: str | None = None,
        free: bool = True,
        temperature: float = 0,
        max_retries: int = 4,
        extra_body: dict | None = None,
        provider: dict | None = None,
    ):
        self.model_name = (
            (model_name + ":free")
            if free and not model_name.endswith(":free")
            else model_name
        )
        self.temperature = temperature
        self.extra_body = extra_body or {}
        if provider:
            self.extra_body["provider"] = provider

        key = api_key or os.getenv("OPENROUTER_API_KEY", "")
        self._client = OpenAI(base_url=self._BASE_URL, api_key=key, max_retries=max_retries)
        self._async_client = AsyncOpenAI(base_url=self._BASE_URL, api_key=key, max_retries=max_retries)

    @staticmethod
    def _clean(text: str) -> str:
        if not text:
            return ""
        text = text.strip()
        if text.startswith("```"):
            text = re.sub(r"^```[a-zA-Z]*\n?", "", text)
            text = re.sub(r"\n?```$", "", text)
        return text.strip()

    def invoke(self, input: str) -> LLMResponse:
        resp = self._client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": input}],
            temperature=self.temperature,
            extra_body=self.extra_body,
        )
        if not resp.choices:
            return LLMResponse(content="")
        return LLMResponse(content=self._clean(resp.choices[0].message.content or ""))

    async def ainvoke(self, input: str) -> LLMResponse:
        resp = await self._async_client.chat.completions.create(
            model=self.model_name,
            messages=[{"role": "user", "content": input}],
            temperature=self.temperature,
            extra_body=self.extra_body,
        )
        if not resp.choices:
            return LLMResponse(content="")
        return LLMResponse(content=self._clean(resp.choices[0].message.content or ""))
