"""
Verification tests for OpenAI-compatible structured LLM client and fallbacks.
"""

from __future__ import annotations

import os
import unittest
from types import SimpleNamespace
from unittest.mock import MagicMock, patch

from openai import APIConnectionError, APIStatusError, BadRequestError, RateLimitError

from src.agents.llm import (
    DEFAULT_GEMINI_MODEL,
    DEFAULT_GROQ_MODEL,
    GEMINI_OPENAI_BASE_URL,
    GROQ_OPENAI_BASE_URL,
    OpenAIStructuredLLM,
)
from src.agents.research import LLMResearchDraft


class TestOpenAIStructuredLLM(unittest.TestCase):
    def test_requires_key_or_base_url(self) -> None:
        with patch.dict(os.environ, {}, clear=True):
            with self.assertRaises(RuntimeError):
                OpenAIStructuredLLM()

    def test_resolves_gemini_free_tier_defaults(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": "gem-test-key"}, clear=True):
            with patch("src.agents.llm.OpenAI") as mock_openai:
                client = OpenAIStructuredLLM()
                self.assertEqual(client.model, DEFAULT_GEMINI_MODEL)
                mock_openai.assert_called_once_with(
                    api_key="gem-test-key",
                    base_url=GEMINI_OPENAI_BASE_URL,
                    max_retries=0,
                )

    def test_resolves_groq_free_tier_defaults(self) -> None:
        with patch.dict(os.environ, {"GROQ_API_KEY": "groq-test-key"}, clear=True):
            with patch("src.agents.llm.OpenAI") as mock_openai:
                client = OpenAIStructuredLLM()
                self.assertEqual(client.model, DEFAULT_GROQ_MODEL)
                mock_openai.assert_called_once_with(
                    api_key="groq-test-key",
                    base_url=GROQ_OPENAI_BASE_URL,
                    max_retries=0,
                )

    def test_falls_back_to_json_object_when_json_schema_rejected(self) -> None:
        with patch.dict(os.environ, {"GROQ_API_KEY": "groq-test-key"}, clear=True):
            mock_sdk_instance = MagicMock()
            mock_sdk_instance.chat.completions.parse.side_effect = BadRequestError(
                message="json_schema is not supported for this model",
                response=MagicMock(status_code=400),
                body=None,
            )
            mock_sdk_instance.chat.completions.create.return_value = SimpleNamespace(
                model="llama-3.3-70b-versatile",
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=(
                                "```json\n"
                                '{"draft_answer": "Apple revenue grew.", '
                                '"claims": [], "insufficient_evidence": false, '
                                '"limitations": []}\n'
                                "```"
                            )
                        )
                    )
                ],
                usage=SimpleNamespace(
                    prompt_tokens=100,
                    completion_tokens=40,
                    total_tokens=140,
                ),
            )

            with patch("src.agents.llm.OpenAI", return_value=mock_sdk_instance):
                client = OpenAIStructuredLLM()
                parsed, model_name, usage = client.generate_structured(
                    schema=LLMResearchDraft,
                    system_prompt="System prompt.",
                    user_prompt="User prompt.",
                )

            self.assertEqual(parsed.draft_answer, "Apple revenue grew.")
            self.assertEqual(model_name, "llama-3.3-70b-versatile")
            self.assertEqual(usage.total_tokens, 140)
            mock_sdk_instance.chat.completions.create.assert_called_once()
            create_kwargs = mock_sdk_instance.chat.completions.create.call_args.kwargs
            self.assertEqual(create_kwargs["response_format"], {"type": "json_object"})

    def test_explicit_json_object_mode_skips_parse_call(self) -> None:
        with patch.dict(
            os.environ,
            {
                "FINSIGHT_LLM_API_KEY": "custom-key",
                "FINSIGHT_LLM_BASE_URL": "https://example.local/v1",
                "FINSIGHT_LLM_MODEL": "custom-model",
                "FINSIGHT_LLM_JSON_MODE": "json_object",
            },
            clear=True,
        ):
            mock_sdk_instance = MagicMock()
            mock_sdk_instance.chat.completions.create.return_value = SimpleNamespace(
                model="custom-model",
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            content=(
                                '{"draft_answer": "Grounded answer.", '
                                '"claims": [], "insufficient_evidence": false, '
                                '"limitations": []}'
                            )
                        )
                    )
                ],
                usage=None,
            )

            with patch("src.agents.llm.OpenAI", return_value=mock_sdk_instance):
                client = OpenAIStructuredLLM()
                parsed, model_name, usage = client.generate_structured(
                    schema=LLMResearchDraft,
                    system_prompt="System.",
                    user_prompt="User.",
                )

            mock_sdk_instance.chat.completions.parse.assert_not_called()
            self.assertEqual(parsed.draft_answer, "Grounded answer.")
            self.assertEqual(model_name, "custom-model")
            self.assertEqual(usage.total_tokens, 0)

    def test_retries_429_respecting_retry_after_header(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": "gem-test-key"}, clear=True):
            mock_response = MagicMock(status_code=429, headers={"Retry-After": "2.5"})
            rate_limit_exc = RateLimitError(
                message="Rate limit exceeded",
                response=mock_response,
                body=None,
            )
            ok_completion = SimpleNamespace(
                model="gemini-2.5-flash",
                choices=[
                    SimpleNamespace(
                        message=SimpleNamespace(
                            parsed=LLMResearchDraft(draft_answer="Recovered answer.")
                        )
                    )
                ],
                usage=SimpleNamespace(
                    prompt_tokens=50, completion_tokens=20, total_tokens=70
                ),
            )
            mock_sdk = MagicMock()
            mock_sdk.chat.completions.parse.side_effect = [rate_limit_exc, ok_completion]

            with patch("src.agents.llm.OpenAI", return_value=mock_sdk), patch(
                "src.agents.llm.time.sleep"
            ) as mock_sleep:
                client = OpenAIStructuredLLM(max_retries=2, retry_base_delay=1.0)
                parsed, _, _ = client.generate_structured(
                    schema=LLMResearchDraft,
                    system_prompt="System.",
                    user_prompt="User.",
                )

            self.assertEqual(parsed.draft_answer, "Recovered answer.")
            self.assertEqual(mock_sdk.chat.completions.parse.call_count, 2)
            mock_sleep.assert_called_once_with(2.5)

    def test_retries_transient_5xx_with_backoff_and_caps_max_retries(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": "gem-test-key"}, clear=True):
            mock_response = MagicMock(status_code=503, headers={})
            exc_503 = APIStatusError(
                message="Service unavailable",
                response=mock_response,
                body=None,
            )
            mock_sdk = MagicMock()
            mock_sdk.chat.completions.parse.side_effect = [exc_503, exc_503, exc_503]

            with patch("src.agents.llm.OpenAI", return_value=mock_sdk), patch(
                "src.agents.llm.time.sleep"
            ) as mock_sleep, patch("src.agents.llm.random.uniform", return_value=0.1):
                client = OpenAIStructuredLLM(
                    max_retries=2,
                    retry_base_delay=1.0,
                    retry_max_delay=10.0,
                )
                with self.assertRaises(APIStatusError):
                    client.generate_structured(
                        schema=LLMResearchDraft,
                        system_prompt="System.",
                        user_prompt="User.",
                    )

            self.assertEqual(mock_sdk.chat.completions.parse.call_count, 3)
            self.assertEqual(
                [call.args[0] for call in mock_sleep.call_args_list],
                [1.1, 2.1],
            )

    def test_does_not_retry_non_retryable_status_error(self) -> None:
        with patch.dict(os.environ, {"GEMINI_API_KEY": "gem-test-key"}, clear=True):
            mock_response = MagicMock(status_code=401, headers={})
            auth_exc = APIStatusError(
                message="Unauthorized",
                response=mock_response,
                body=None,
            )
            mock_sdk = MagicMock()
            mock_sdk.chat.completions.parse.side_effect = auth_exc

            with patch("src.agents.llm.OpenAI", return_value=mock_sdk), patch(
                "src.agents.llm.time.sleep"
            ) as mock_sleep:
                client = OpenAIStructuredLLM(max_retries=3)
                with self.assertRaises(APIStatusError):
                    client.generate_structured(
                        schema=LLMResearchDraft,
                        system_prompt="System.",
                        user_prompt="User.",
                    )

            self.assertEqual(mock_sdk.chat.completions.parse.call_count, 1)
            mock_sleep.assert_not_called()


if __name__ == "__main__":
    unittest.main(verbosity=2)
