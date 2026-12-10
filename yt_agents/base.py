"""BaseAgent: prompt -> LLM -> local validation -> repair loop."""

from __future__ import annotations

import json
import logging
import time
from abc import ABC, abstractmethod
from typing import Any, Generic, TypeVar

from pydantic import BaseModel, ValidationError

from .config import Settings
from .llm import LLMBackend, LLMError

log = logging.getLogger(__name__)

InT = TypeVar("InT")
OutT = TypeVar("OutT", bound=BaseModel)


class AgentFailure(RuntimeError):
    def __init__(self, agent: str, message: str, last_output: str | None = None) -> None:
        super().__init__(f"[{agent}] {message}")
        self.agent = agent
        self.last_output = last_output


class BaseAgent(ABC, Generic[InT, OutT]):
    """Subclasses define the role prompt, the task prompt, and the output model."""

    name: str = "agent"          # machine name used in logs
    codename: str = "Agent"      # human-facing name (Quill, Reel, Beacon)
    title: str = ""              # role title
    tagline: str = ""            # one-line description
    output_model: type[OutT]

    def __init__(self, backend: LLMBackend, settings: Settings) -> None:
        self.backend = backend
        self.settings = settings
        self.warnings: list[str] = []

    # ---- to implement -------------------------------------------------- #
    @property
    @abstractmethod
    def system_prompt(self) -> str: ...

    @abstractmethod
    def build_prompt(self, payload: InT) -> str: ...

    def build_context(self, payload: InT) -> dict[str, Any]:
        """Structured context for the mock backend (and logging)."""
        return {"payload": payload}

    def post_process(self, output: OutT, payload: InT) -> OutT:
        """Deterministic fix-ups and soft checks (append to self.warnings)."""
        return output

    # ---- runtime ------------------------------------------------------- #
    def run(self, payload: InT) -> OutT:
        self.warnings = []
        prompt = self.build_prompt(payload)
        context = self.build_context(payload)
        last_text: str | None = None
        attempts = self.settings.max_repair_attempts + 1

        for attempt in range(1, attempts + 1):
            t0 = time.perf_counter()
            try:
                last_text = self.backend.generate(
                    system=self.system_prompt,
                    prompt=prompt,
                    output_model=self.output_model,
                    context=context,
                )
            except LLMError as e:
                raise AgentFailure(self.name, str(e)) from e
            log.info("%s: attempt %d returned in %.1fs", self.name, attempt, time.perf_counter() - t0)

            try:
                output = self.output_model.model_validate_json(last_text)
                return self.post_process(output, payload)
            except (ValidationError, ValueError) as err:
                errors = _format_errors(err)
                log.warning("%s: validation failed (attempt %d/%d): %s", self.name, attempt, attempts, errors)
                if attempt == attempts:
                    raise AgentFailure(self.name, f"output failed validation: {errors}", last_text) from err
                prompt = self._repair_prompt(self.build_prompt(payload), last_text, errors)

        raise AgentFailure(self.name, "unreachable")  # pragma: no cover

    @staticmethod
    def _repair_prompt(original: str, bad_output: str, errors: str) -> str:
        return (
            f"{original}\n\n"
            "<previous_attempt>\n"
            f"{bad_output}\n"
            "</previous_attempt>\n\n"
            "<validation_errors>\n"
            f"{errors}\n"
            "</validation_errors>\n\n"
            "Your previous attempt failed the validation rules above. Return the complete, "
            "corrected JSON object. Keep everything that was valid; fix only what the errors name."
        )


def _format_errors(err: Exception) -> str:
    if isinstance(err, ValidationError):
        return "; ".join(
            f"{'.'.join(str(p) for p in e['loc']) or '<root>'}: {e['msg']}" for e in err.errors()
        )
    return str(err)


def dump(model: BaseModel) -> str:
    """Compact JSON for embedding upstream output into downstream prompts."""
    return json.dumps(model.model_dump(mode="json"), ensure_ascii=False, indent=1)
