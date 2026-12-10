"""YouTube Automation Agent: the Studio Crew.

Quill  (Script & Strategy) -> Reel (Video Editing & Assets) -> Beacon (SEO & Packaging)
"""

from .base import AgentFailure, BaseAgent
from .config import Settings
from .editing_agent import VideoEditingAgent
from .llm import ClaudeBackend, GeminiBackend, LLMBackend, LLMError, MockBackend, make_backend
from .schemas import (
    EditingOutput,
    PipelineResult,
    ScriptOutput,
    SEOOutput,
    VideoBrief,
)
from .script_agent import ScriptStrategyAgent
from .seo_agent import SEOInput, SEOPackagingAgent
from .state import PipelineState, Step
from .orchestrator import YouTubeOrchestrator, render_markdown
from .crew import ROSTER, CrewMember, StudioCrew, resolve

# Friendly names for the agent classes.
Quill = ScriptStrategyAgent
Reel = VideoEditingAgent
Beacon = SEOPackagingAgent

__all__ = [
    "AgentFailure", "BaseAgent", "Settings", "VideoEditingAgent", "ClaudeBackend", "LLMBackend",
    "LLMError", "MockBackend", "EditingOutput", "PipelineResult", "ScriptOutput", "SEOOutput",
    "VideoBrief", "ScriptStrategyAgent", "SEOInput", "SEOPackagingAgent", "PipelineState", "Step",
    "YouTubeOrchestrator", "render_markdown", "ROSTER", "CrewMember", "StudioCrew", "resolve",
    "Quill", "Reel", "Beacon", "GeminiBackend", "make_backend",
]
