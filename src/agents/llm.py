"""
Shared OpenAI-compatible structured LLM client for FinSight agents.

Supports official OpenAI as well as free/open-weights OpenAI-compatible
providers (Google AI Studio / Gemini, Groq, GitHub Models, OpenRouter, or
local servers) via environment variables or explicit arguments.
"""

from __future__ import annotations

import json
import os
import random
import re
import time
from collections.abc import Callable
from typing import Literal, Protocol, TypeVar

from dotenv import load_dotenv
from openai import (
    APIConnectionError,
    APIStatusError,
    APITimeoutError,
    BadRequestError,
    OpenAI,
    RateLimitError,
    UnprocessableEntityError,
)
from pydantic import BaseModel, ConfigDict


# Load .env once at module import without overriding existing process env vars.
load_dotenv(override=False)

DEFAULT_OPENAI_MODEL = "gpt-4o-mini"
DEFAULT_GEMINI_MODEL = "gemini-2.5-flash"
DEFAULT_GROQ_MODEL = "llama-3.3-70b-versatile"
DEFAULT_GITHUB_MODEL = "gpt-4o-mini"

DEFAULT_MAX_RETRIES = 3
DEFAULT_RETRY_BASE_DELAY = 1.0
DEFAULT_RETRY_MAX_DELAY = 30.0

GEMINI_OPENAI_BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai/"
GROQ_OPENAI_BASE_URL = "https://api.groq.com/openai/v1"
GITHUB_MODELS_BASE_URL = "https://models.inference.ai.azure.com"

StructuredMode = Literal["auto", "json_schema", "json_object"]
SchemaT = TypeVar("SchemaT", bound=BaseModel)
ResultT = TypeVar("ResultT")

_CODE_FENCE_PATTERN = re.compile(
    r"^\s*```(?:json)?\s*(.*?)\s*```\s*$",
    re.DOTALL | re.IGNORECASE,
)


class LLMUsage(BaseModel):
    """Token accounting for an LLM call."""

    model_config = ConfigDict(frozen=True)

    prompt_tokens: int = 0
    completion_tokens: int = 0
    total_tokens: int = 0


class StructuredLLMClient(Protocol):
    """Protocol for structured Pydantic generation across FinSight agents."""

    def generate_structured(
        self,
        *,
        schema: type[SchemaT],
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[SchemaT, str, LLMUsage]: ...


def _resolve_provider_config(
    *,
    model: str | None,
    api_key: str | None,
    base_url: str | None,
) -> tuple[str, str, str | None]:
    """
    Resolve (api_key, model, base_url) from explicit parameters or environment.

    Resolution priority:
    1. Explicit args / FINSIGHT_LLM_* env vars / OPENAI_* env vars
    2. GEMINI_API_KEY (Google AI Studio free tier OpenAI-compat endpoint)
    3. GROQ_API_KEY (Groq free tier OpenAI-compat endpoint)
    4. GITHUB_TOKEN (GitHub Models OpenAI-compat endpoint)
    5. Custom base_url without key (e.g. local Ollama/vLLM server)
    """
    env_model = os.getenv("FINSIGHT_LLM_MODEL")
    env_base_url = os.getenv("FINSIGHT_LLM_BASE_URL") or os.getenv("OPENAI_BASE_URL")
    resolved_base_url = base_url or env_base_url

    explicit_key = (
        api_key
        or os.getenv("FINSIGHT_LLM_API_KEY")
        or os.getenv("OPENAI_API_KEY")
    )
    if explicit_key:
        return (
            explicit_key,
            model or env_model or DEFAULT_OPENAI_MODEL,
            resolved_base_url,
        )

    gemini_key = os.getenv("GEMINI_API_KEY")
    if gemini_key:
        return (
            gemini_key,
            model or env_model or DEFAULT_GEMINI_MODEL,
            resolved_base_url or GEMINI_OPENAI_BASE_URL,
        )

    groq_key = os.getenv("GROQ_API_KEY")
    if groq_key:
        return (
            groq_key,
            model or env_model or DEFAULT_GROQ_MODEL,
            resolved_base_url or GROQ_OPENAI_BASE_URL,
        )

    github_token = os.getenv("GITHUB_TOKEN")
    if github_token:
        return (
            github_token,
            model or env_model or DEFAULT_GITHUB_MODEL,
            resolved_base_url or GITHUB_MODELS_BASE_URL,
        )

    if resolved_base_url:
        return (
            "local-placeholder",
            model or env_model or DEFAULT_OPENAI_MODEL,
            resolved_base_url,
        )

    raise RuntimeError(
        "No LLM API key or base URL is configured. Set one of "
        "GEMINI_API_KEY, GROQ_API_KEY, GITHUB_TOKEN, FINSIGHT_LLM_API_KEY, "
        "OPENAI_API_KEY, or FINSIGHT_LLM_BASE_URL."
    )


def _strip_json_code_fences(content: str) -> str:
    match = _CODE_FENCE_PATTERN.match(content)
    if match is not None:
        return match.group(1)
    return content.strip()


def _is_retryable_error(exc: Exception) -> bool:
    if isinstance(exc, (RateLimitError, APIConnectionError, APITimeoutError)):
        return True
    if isinstance(exc, APIStatusError):
        return exc.status_code == 429 or exc.status_code >= 500
    return False


def _parse_retry_after_seconds(exc: Exception) -> float | None:
    response = getattr(exc, "response", None)
    headers = getattr(response, "headers", None)
    if headers is None:
        return None
    raw_value = headers.get("retry-after") or headers.get("Retry-After")
    if raw_value is None:
        return None
    try:
        delay = float(str(raw_value).strip())
    except ValueError:
        return None
    return delay if delay >= 0.0 else None


def _env_int(name: str, default: int) -> int:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = int(raw.strip())
    except ValueError:
        return default
    return max(0, value)


def _env_float(name: str, default: float) -> float:
    raw = os.getenv(name)
    if raw is None or not raw.strip():
        return default
    try:
        value = float(raw.strip())
    except ValueError:
        return default
    return max(0.0, value)


def _extract_usage(usage_obj: object | None) -> LLMUsage:
    if usage_obj is None:
        return LLMUsage()
    return LLMUsage(
        prompt_tokens=getattr(usage_obj, "prompt_tokens", 0) or 0,
        completion_tokens=getattr(usage_obj, "completion_tokens", 0) or 0,
        total_tokens=getattr(usage_obj, "total_tokens", 0) or 0,
    )


class OpenAIStructuredLLM:
    """
    OpenAI-compatible structured-output client.

    Uses `chat.completions.parse` (strict JSON schema) by default and
    automatically falls back to `response_format={"type": "json_object"}`
    plus Pydantic validation when an OpenAI-compatible provider rejects
    `json_schema` mode.
    """

    def __init__(
        self,
        model: str | None = None,
        api_key: str | None = None,
        base_url: str | None = None,
        temperature: float = 0.0,
        structured_mode: StructuredMode | None = None,
        max_retries: int | None = None,
        retry_base_delay: float | None = None,
        retry_max_delay: float | None = None,
    ) -> None:
        resolved_key, resolved_model, resolved_base_url = _resolve_provider_config(
            model=model,
            api_key=api_key,
            base_url=base_url,
        )

        env_mode = os.getenv("FINSIGHT_LLM_JSON_MODE", "auto").strip().lower()
        effective_mode = structured_mode or (
            env_mode if env_mode in ("auto", "json_schema", "json_object") else "auto"
        )

        self._model = resolved_model
        self._temperature = temperature
        self._structured_mode: StructuredMode = effective_mode  # type: ignore[assignment]
        self._max_retries = (
            max(0, max_retries)
            if max_retries is not None
            else _env_int("FINSIGHT_LLM_MAX_RETRIES", DEFAULT_MAX_RETRIES)
        )
        self._retry_base_delay = (
            max(0.0, retry_base_delay)
            if retry_base_delay is not None
            else _env_float("FINSIGHT_LLM_RETRY_BASE_DELAY", DEFAULT_RETRY_BASE_DELAY)
        )
        self._retry_max_delay = (
            max(0.0, retry_max_delay)
            if retry_max_delay is not None
            else _env_float("FINSIGHT_LLM_RETRY_MAX_DELAY", DEFAULT_RETRY_MAX_DELAY)
        )
        # Disable SDK-level retries so our wrapper owns backoff and Retry-After.
        self._client = OpenAI(
            api_key=resolved_key,
            base_url=resolved_base_url,
            max_retries=0,
        )

    @property
    def model(self) -> str:
        return self._model

    @property
    def structured_mode(self) -> StructuredMode:
        return self._structured_mode

    def generate_structured(
        self,
        *,
        schema: type[SchemaT],
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[SchemaT, str, LLMUsage]:
        if self._structured_mode == "json_object":
            return self._generate_with_json_object(
                schema=schema,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )

        try:
            return self._generate_with_json_schema(
                schema=schema,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )
        except (BadRequestError, UnprocessableEntityError, ValueError) as exc:
            if self._structured_mode == "json_schema":
                raise RuntimeError(
                    f"Model {self._model} failed strict json_schema parsing: {exc}"
                ) from exc
            return self._generate_with_json_object(
                schema=schema,
                system_prompt=system_prompt,
                user_prompt=user_prompt,
            )

    def _call_with_retry(self, func: Callable[[], ResultT]) -> ResultT:
        """Execute an LLM SDK call with exponential backoff, jitter, and Retry-After."""
        for attempt in range(self._max_retries + 1):
            try:
                return func()
            except Exception as exc:
                if attempt >= self._max_retries or not _is_retryable_error(exc):
                    raise

                retry_after = _parse_retry_after_seconds(exc)
                if retry_after is not None:
                    delay = min(self._retry_max_delay, retry_after)
                else:
                    base = min(
                        self._retry_max_delay,
                        self._retry_base_delay * (2 ** attempt),
                    )
                    delay = min(
                        self._retry_max_delay,
                        base + random.uniform(0.0, base * 0.25),
                    )
                time.sleep(delay)

        raise RuntimeError("Retry loop exited unexpectedly.")

    def _generate_with_json_schema(
        self,
        *,
        schema: type[SchemaT],
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[SchemaT, str, LLMUsage]:
        completion = self._call_with_retry(
            lambda: self._client.chat.completions.parse(
                model=self._model,
                temperature=self._temperature,
                messages=[
                    {"role": "system", "content": system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format=schema,
            )
        )

        message = completion.choices[0].message
        if message.parsed is None:
            refusal = getattr(message, "refusal", None) or "No parsed output returned."
            raise ValueError(
                f"Model {self._model} did not return a parsed {schema.__name__}: {refusal}"
            )

        return (
            message.parsed,
            completion.model or self._model,
            _extract_usage(completion.usage),
        )

    def _generate_with_json_object(
        self,
        *,
        schema: type[SchemaT],
        system_prompt: str,
        user_prompt: str,
    ) -> tuple[SchemaT, str, LLMUsage]:
        schema_json = json.dumps(schema.model_json_schema(), separators=(",", ":"))
        augmented_system_prompt = (
            f"{system_prompt.strip()}\n\n"
            "Respond ONLY with a single valid JSON object matching this JSON Schema:\n"
            f"{schema_json}"
        )

        completion = self._call_with_retry(
            lambda: self._client.chat.completions.create(
                model=self._model,
                temperature=self._temperature,
                messages=[
                    {"role": "system", "content": augmented_system_prompt},
                    {"role": "user", "content": user_prompt},
                ],
                response_format={"type": "json_object"},
            )
        )

        content = completion.choices[0].message.content or ""
        cleaned = _strip_json_code_fences(content)
        parsed = schema.model_validate_json(cleaned)

        return (
            parsed,
            completion.model or self._model,
            _extract_usage(completion.usage),
        )
