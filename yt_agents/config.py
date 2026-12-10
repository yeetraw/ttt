"""Runtime configuration, read from environment variables (and .env if present)."""

from __future__ import annotations

import os
from dataclasses import dataclass, field
from pathlib import Path

try:  # optional dependency
    from dotenv import load_dotenv

    load_dotenv()
except ImportError:  # pragma: no cover
    pass


def _default_provider() -> str:
    explicit = os.getenv("YT_AGENT_PROVIDER")
    if explicit:
        return explicit.lower()
    if os.getenv("ANTHROPIC_API_KEY") or os.getenv("ANTHROPIC_AUTH_TOKEN"):
        return "claude"
    if os.getenv("GEMINI_API_KEY") or os.getenv("GOOGLE_API_KEY"):
        return "gemini"
    return "claude"


@dataclass(frozen=True)
class Settings:
    # Which AI service the crew uses: "claude", "gemini" (free tier) or "mock".
    provider: str = field(default_factory=_default_provider)
    gemini_model: str = field(default_factory=lambda: os.getenv("GEMINI_MODEL", "gemini-2.5-flash"))
    model: str = field(default_factory=lambda: os.getenv("YT_AGENT_MODEL", "claude-opus-5-5"))
    # Claude Opus 5.5 defaults to "medium"; creative + planning work benefits from "high".
    effort: str = field(default_factory=lambda: os.getenv("YT_AGENT_EFFORT", "high"))
    max_tokens: int = field(default_factory=lambda: int(os.getenv("YT_AGENT_MAX_TOKENS", "64000")))
    # How many times an agent may re-ask the model after local validation fails.
    max_repair_attempts: int = field(default_factory=lambda: int(os.getenv("YT_AGENT_REPAIRS", "2")))
    # Server-side refusal fallback ("default" lets the API choose the fallback model).
    enable_fallbacks: bool = field(
        default_factory=lambda: os.getenv("YT_AGENT_FALLBACKS", "1") not in {"0", "false", "False"}
    )
    output_dir: Path = field(default_factory=lambda: Path(os.getenv("YT_AGENT_OUTPUT_DIR", "outputs")))
    youtube_api_key: str | None = field(default_factory=lambda: os.getenv("YOUTUBE_API_KEY") or None)
    words_per_minute: int = field(default_factory=lambda: int(os.getenv("YT_AGENT_WPM", "155")))
