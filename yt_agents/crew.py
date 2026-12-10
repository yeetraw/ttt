"""The Studio Crew: Quill, Reel and Beacon, together or one at a time.

Together:
    crew.work_together(brief)                 # Quill -> Reel -> Beacon

Separately (each solo job is saved as its own run, so another member can pick it up later):
    crew.assign("quill", brief=brief)
    crew.assign("reel", script=script)        # or run_id=<a run that has a script>
    crew.assign("beacon", run_id=run_id)      # editing output is optional for Beacon

Any subset:
    crew.assign_many(["quill", "beacon"], brief=brief)
"""

from __future__ import annotations

import logging
from dataclasses import dataclass

from .base import AgentFailure, BaseAgent
from .config import Settings
from .editing_agent import VideoEditingAgent
from .llm import LLMBackend
from .orchestrator import YouTubeOrchestrator
from .schemas import EditingOutput, PipelineResult, ScriptOutput, VideoBrief
from .script_agent import ScriptStrategyAgent
from .seo_agent import SEOPackagingAgent
from .state import PipelineState, Step, StepRecord

log = logging.getLogger("crew")


@dataclass(frozen=True)
class CrewMember:
    key: str                     # what you type: "quill", "reel", "beacon"
    agent_cls: type[BaseAgent]
    step: Step
    needs: str                   # what the member works from
    delivers: str                # files it writes

    @property
    def name(self) -> str:
        return self.agent_cls.codename

    @property
    def title(self) -> str:
        return self.agent_cls.title

    @property
    def tagline(self) -> str:
        return self.agent_cls.tagline


ROSTER: dict[str, CrewMember] = {
    "quill": CrewMember("quill", ScriptStrategyAgent, Step.SCRIPT,
                        needs="a topic or brief", delivers="01_script.json"),
    "reel": CrewMember("reel", VideoEditingAgent, Step.EDITING,
                       needs="a script (from Quill or a JSON file)", delivers="02_editing.json, edl.csv"),
    "beacon": CrewMember("beacon", SEOPackagingAgent, Step.SEO,
                         needs="a script; uses Reel's edit plan if there is one",
                         delivers="03_seo.json, youtube_upload_body.json"),
}

# Accept role words too, e.g. "script", "editor", "seo".
ALIASES = {
    "script": "quill", "writer": "quill", "strategy": "quill", "1": "quill",
    "editing": "reel", "editor": "reel", "edit": "reel", "video": "reel", "2": "reel",
    "seo": "beacon", "packaging": "beacon", "thumbnail": "beacon", "3": "beacon",
}


def resolve(name: str) -> CrewMember:
    key = name.strip().lower()
    key = ALIASES.get(key, key)
    if key not in ROSTER:
        raise KeyError(f"Unknown crew member '{name}'. Choose from: {', '.join(ROSTER)}")
    return ROSTER[key]


class StudioCrew:
    """The group. Shares one backend, one settings object and one output folder."""

    name = "Studio Crew"

    def __init__(self, backend: LLMBackend, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.orchestrator = YouTubeOrchestrator(backend, self.settings)

    @property
    def members(self) -> list[CrewMember]:
        return list(ROSTER.values())

    @property
    def current_run_id(self) -> str | None:
        return self.orchestrator.current_run_id

    # ---- together --------------------------------------------------------- #
    def work_together(self, brief: VideoBrief) -> PipelineResult:
        log.info("%s: %s working together", self.name, " -> ".join(m.name for m in self.members))
        return self.orchestrator.run(brief)

    def resume(self, run_id: str, from_member: str | None = None) -> PipelineResult:
        state = PipelineState.load(self.settings.output_dir, run_id)
        step = resolve(from_member).step if from_member else None
        return self.orchestrator.run(state=state, from_step=step)

    # ---- separately ------------------------------------------------------- #
    def assign(
        self,
        member: str,
        *,
        brief: VideoBrief | None = None,
        script: ScriptOutput | None = None,
        editing: EditingOutput | None = None,
        run_id: str | None = None,
    ) -> PipelineResult:
        """Give one crew member a solo job."""
        return self.assign_many([member], brief=brief, script=script, editing=editing, run_id=run_id)

    def assign_many(
        self,
        members: list[str],
        *,
        brief: VideoBrief | None = None,
        script: ScriptOutput | None = None,
        editing: EditingOutput | None = None,
        run_id: str | None = None,
    ) -> PipelineResult:
        """Run any subset of the crew, in pipeline order."""
        chosen = [resolve(m) for m in members]
        state = self._prepare_state(brief=brief, script=script, editing=editing, run_id=run_id)
        steps = [m.step for m in chosen]

        # Check inputs up front so the error names the missing hand-off.
        if Step.EDITING in steps and state.script is None and Step.SCRIPT not in steps:
            raise AgentFailure("crew", "Reel needs a script: pass script=..., run_id=..., or include Quill.")
        if Step.SEO in steps and state.script is None and Step.SCRIPT not in steps:
            raise AgentFailure("crew", "Beacon needs a script: pass script=..., run_id=..., or include Quill.")

        log.info("%s: assigning %s", self.name, ", ".join(m.name for m in chosen))
        return self.orchestrator.run_steps(state, steps)

    # ---- helpers ---------------------------------------------------------- #
    def _prepare_state(
        self,
        *,
        brief: VideoBrief | None,
        script: ScriptOutput | None,
        editing: EditingOutput | None,
        run_id: str | None,
    ) -> PipelineState:
        if run_id:
            state = PipelineState.load(self.settings.output_dir, run_id)
            if brief:
                state.brief = brief
        else:
            if brief is None:
                topic = script.working_title if script else "untitled video"
                brief = VideoBrief(topic=topic)
            state = PipelineState.new(brief)

        # Work handed in from outside (e.g. a JSON file) is marked "provided".
        if script is not None:
            state.script = script
            state.steps[Step.SCRIPT] = StepRecord(status="provided")
        if editing is not None:
            state.editing = editing
            state.steps[Step.EDITING] = StepRecord(status="provided")
        return state
