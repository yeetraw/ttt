"""LLM backends.

``ClaudeBackend`` calls the Claude API with structured outputs, adaptive
thinking, an explicit effort level, streaming, and server-side refusal
fallbacks (opt-out with YT_AGENT_FALLBACKS=0).

``GeminiBackend`` calls Google Gemini (free tier) through its OpenAI-compatible
endpoint with JSON-schema output.

``MockBackend`` returns deterministic, schema-valid output with no network calls.
It powers ``--mock`` dry runs and the test suite.
"""

from __future__ import annotations

import json
import logging
from typing import Any, Protocol

from pydantic import BaseModel

from .config import Settings

log = logging.getLogger(__name__)


class LLMError(RuntimeError):
    """Raised when the model cannot produce a usable answer."""


class LLMBackend(Protocol):
    def generate(
        self,
        *,
        system: str,
        prompt: str,
        output_model: type[BaseModel],
        context: dict[str, Any],
    ) -> str:
        """Return raw JSON text intended to validate against ``output_model``."""
        ...


# --------------------------------------------------------------------------- #
# Claude
# --------------------------------------------------------------------------- #


class ClaudeBackend:
    FALLBACK_BETA = "server-side-fallback-2026-07-01"

    def __init__(self, settings: Settings, client: Any | None = None) -> None:
        import anthropic

        self._anthropic = anthropic
        self.settings = settings
        # Credentials resolve from ANTHROPIC_API_KEY / ANTHROPIC_AUTH_TOKEN / `ant auth login`.
        self.client = client or anthropic.Anthropic(max_retries=4)
        self._schema_cache: dict[type[BaseModel], dict[str, Any]] = {}

    def _schema(self, model: type[BaseModel]) -> dict[str, Any]:
        if model not in self._schema_cache:
            self._schema_cache[model] = self._anthropic.transform_schema(model)
        return self._schema_cache[model]

    def generate(
        self,
        *,
        system: str,
        prompt: str,
        output_model: type[BaseModel],
        context: dict[str, Any],
    ) -> str:
        s = self.settings
        kwargs: dict[str, Any] = dict(
            model=s.model,
            max_tokens=s.max_tokens,
            system=system,
            messages=[{"role": "user", "content": prompt}],
            thinking={"type": "adaptive"},
            output_config={
                "effort": s.effort,
                "format": {"type": "json_schema", "schema": self._schema(output_model)},
            },
        )
        if s.enable_fallbacks:
            kwargs["betas"] = [self.FALLBACK_BETA]
            kwargs["fallbacks"] = "default"

        a = self._anthropic
        try:
            with self.client.beta.messages.stream(**kwargs) as stream:
                message = stream.get_final_message()
        except a.AuthenticationError as e:
            raise LLMError(
                "Claude authentication failed. Set ANTHROPIC_API_KEY or run `ant auth login`."
            ) from e
        except a.BadRequestError as e:
            raise LLMError(f"Claude rejected the request: {e.message}") from e
        except a.RateLimitError as e:  # SDK already retried with backoff
            raise LLMError("Claude rate limit persisted after retries; try again later.") from e
        except a.APIStatusError as e:
            raise LLMError(f"Claude API error {e.status_code}: {e.message}") from e
        except a.APIConnectionError as e:
            raise LLMError("Could not reach the Claude API (network error).") from e

        log.debug(
            "claude usage: in=%s out=%s model=%s",
            message.usage.input_tokens,
            message.usage.output_tokens,
            message.model,
        )
        if message.stop_reason == "refusal":
            details = getattr(message, "stop_details", None)
            category = getattr(details, "category", None) if details else None
            raise LLMError(f"Claude declined this request (category={category}).")
        if message.stop_reason == "max_tokens":
            raise LLMError("Output hit max_tokens; raise YT_AGENT_MAX_TOKENS or shorten the video.")

        text = "".join(b.text for b in message.content if b.type == "text").strip()
        if not text:
            raise LLMError("Claude returned no text content.")
        return text


# --------------------------------------------------------------------------- #
# Mock (offline)
# --------------------------------------------------------------------------- #


class MockBackend:
    """Offline backend: builds deterministic outputs from the pipeline context."""

    def generate(
        self,
        *,
        system: str,
        prompt: str,
        output_model: type[BaseModel],
        context: dict[str, Any],
    ) -> str:
        from . import mock_data

        builder = mock_data.BUILDERS.get(output_model.__name__)
        if builder is None:
            raise LLMError(f"MockBackend has no builder for {output_model.__name__}")
        return json.dumps(builder(context))


# --------------------------------------------------------------------------- #
# Google Gemini (free tier) - OpenAI-compatible endpoint, stdlib HTTP
# --------------------------------------------------------------------------- #


def _inline_refs(schema: dict[str, Any]) -> dict[str, Any]:
    """Inline $ref/$defs and drop keywords Gemini's schema support may reject."""
    defs = schema.get("$defs", {})
    drop = {"$defs", "title", "default"}

    def walk(node: Any) -> Any:
        if isinstance(node, dict):
            if "$ref" in node:
                return walk(defs[node["$ref"].split("/")[-1]])
            return {k: walk(v) for k, v in node.items() if k not in drop}
        if isinstance(node, list):
            return [walk(v) for v in node]
        return node

    return walk(schema)


class _GeminiHTTPError(Exception):
    def __init__(self, status: int, body: str) -> None:
        super().__init__(f"HTTP {status}")
        self.status = status
        self.body = body


class GeminiBackend:
    """Calls Gemini through its OpenAI-compatible endpoint with JSON-schema output.

    Key: GEMINI_API_KEY (sent as ``Authorization: Bearer <key>``).
    Model: GEMINI_MODEL (default ``gemini-2.5-flash``; any free-tier Gemini model works).
    """

    BASE_URL = "https://generativelanguage.googleapis.com/v1beta/openai"

    def __init__(self, settings: Settings, api_key: str | None = None, transport: Any | None = None) -> None:
        import os

        self.settings = settings
        self.api_key = api_key or os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY")
        if not self.api_key:
            raise LLMError("Set GEMINI_API_KEY (free key: https://aistudio.google.com/app/apikey).")
        self.model = settings.gemini_model
        self._post = transport or self._http_post
        self._schema_cache: dict[type[BaseModel], dict[str, Any]] = {}
        self._schema_supported = True

    def _schema(self, model: type[BaseModel]) -> dict[str, Any]:
        if model not in self._schema_cache:
            self._schema_cache[model] = _inline_refs(model.model_json_schema())
        return self._schema_cache[model]

    def _http_post(self, url: str, body: dict[str, Any]) -> dict[str, Any]:
        import urllib.error
        import urllib.request

        req = urllib.request.Request(
            url,
            data=json.dumps(body).encode("utf-8"),
            headers={"Content-Type": "application/json", "Authorization": f"Bearer {self.api_key}"},
            method="POST",
        )
        try:
            with urllib.request.urlopen(req, timeout=600) as resp:  # noqa: S310 (fixed https host)
                return json.loads(resp.read().decode("utf-8"))
        except urllib.error.HTTPError as e:
            raise _GeminiHTTPError(e.code, e.read().decode("utf-8", "replace")) from e
        except urllib.error.URLError as e:
            raise LLMError(f"Could not reach the Gemini API: {e.reason}") from e

    def generate(
        self,
        *,
        system: str,
        prompt: str,
        output_model: type[BaseModel],
        context: dict[str, Any],
    ) -> str:
        import time

        schema = self._schema(output_model)
        url = f"{self.BASE_URL}/chat/completions"
        delay = 5.0
        for attempt in range(1, 6):
            user_text = prompt
            body: dict[str, Any] = {
                "model": self.model,
                "max_tokens": min(self.settings.max_tokens, 65536),
            }
            if self._schema_supported:
                body["response_format"] = {
                    "type": "json_schema",
                    "json_schema": {"name": output_model.__name__, "schema": schema},
                }
            else:  # fall back to describing the schema in the prompt
                body["response_format"] = {"type": "json_object"}
                user_text = f"{prompt}\n\nReturn JSON matching this JSON Schema exactly:\n{json.dumps(schema)}"
            body["messages"] = [
                {"role": "system", "content": system},
                {"role": "user", "content": user_text},
            ]
            try:
                data = self._post(url, body)
            except _GeminiHTTPError as e:
                if e.status == 400 and self._schema_supported and "schema" in e.body.lower():
                    log.warning("Gemini rejected the response schema; describing it in the prompt instead.")
                    self._schema_supported = False
                    continue
                if e.status in (429, 500, 502, 503, 504) and attempt < 5:
                    log.warning("Gemini HTTP %s; retrying in %.0fs (free-tier limits are tight).", e.status, delay)
                    time.sleep(delay)
                    delay *= 2
                    continue
                if e.status in (401, 403):
                    raise LLMError(f"Gemini rejected the API key (HTTP {e.status}): {e.body[:200]}") from e
                if e.status == 404:
                    raise LLMError(f"Gemini model '{self.model}' not found; set GEMINI_MODEL.") from e
                raise LLMError(f"Gemini API error {e.status}: {e.body[:300]}") from e

            choices = data.get("choices") or []
            if not choices:
                raise LLMError(f"Gemini returned no choices: {str(data)[:200]}")
            choice = choices[0]
            reason = choice.get("finish_reason", "")
            if reason == "length":
                raise LLMError("Gemini output hit the token limit; shorten the video or use a bigger model.")
            if reason == "content_filter":
                raise LLMError("Gemini stopped the response (content filter).")
            text = ((choice.get("message") or {}).get("content") or "").strip()
            if text.startswith("```"):
                text = text.strip("`").removeprefix("json").strip()
            if not text:
                raise LLMError("Gemini returned an empty response.")
            usage = data.get("usage", {})
            log.debug("gemini usage: in=%s out=%s", usage.get("prompt_tokens"), usage.get("completion_tokens"))
            return text
        raise LLMError("Gemini kept failing after retries.")


def make_backend(settings: Settings) -> LLMBackend:
    """Pick the backend from settings.provider ('claude' | 'gemini' | 'mock')."""
    if settings.provider == "gemini":
        return GeminiBackend(settings)
    if settings.provider == "mock":
        return MockBackend()
    return ClaudeBackend(settings)
