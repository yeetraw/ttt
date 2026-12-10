"""Core orchestrator: runs Quill -> Reel -> Beacon (or any subset) over shared state."""

from __future__ import annotations

import csv
import json
import logging

from integrations.timing import fmt_tc, fmt_ts
from integrations.youtube_api import build_upload_body, research_topic

from .base import AgentFailure
from .config import Settings
from .editing_agent import VideoEditingAgent
from .llm import LLMBackend
from .schemas import PipelineResult, VideoBrief
from .script_agent import ScriptStrategyAgent
from .seo_agent import SEOInput, SEOPackagingAgent
from .state import STEP_ORDER, PipelineState, Step

log = logging.getLogger("orchestrator")

AGENT_NAMES = {
    Step.SCRIPT: ScriptStrategyAgent.codename,
    Step.EDITING: VideoEditingAgent.codename,
    Step.SEO: SEOPackagingAgent.codename,
}


class YouTubeOrchestrator:
    """Coordinates state and passes outputs Quill (1) -> Reel (2) -> Beacon (3)."""

    def __init__(self, backend: LLMBackend, settings: Settings | None = None) -> None:
        self.settings = settings or Settings()
        self.backend = backend
        self.script_agent = ScriptStrategyAgent(backend, self.settings)
        self.editing_agent = VideoEditingAgent(backend, self.settings)
        self.seo_agent = SEOPackagingAgent(backend, self.settings)
        self.current_run_id: str | None = None

    # ------------------------------------------------------------------ #
    def run(
        self,
        brief: VideoBrief | None = None,
        *,
        state: PipelineState | None = None,
        from_step: Step | None = None,
    ) -> PipelineResult:
        if state is None:
            if brief is None:
                raise ValueError("Provide a brief or an existing state")
            if not brief.research_notes and self.settings.youtube_api_key:
                log.info("Researching competitors via YouTube Data API...")
                brief.research_notes = research_topic(self.settings.youtube_api_key, brief.topic)
            state = PipelineState.new(brief)

        start = STEP_ORDER.index(from_step) if from_step else 0
        steps = [
            s for s in STEP_ORDER[start:]
            if from_step is not None or state.steps[s].status not in {"done", "provided"}
        ]
        return self.run_steps(state, steps)

    def run_steps(self, state: PipelineState, steps: list[Step]) -> PipelineResult:
        """Run exactly ``steps`` (in pipeline order) on ``state``. Used for solo agent work."""
        root = self.settings.output_dir
        self.current_run_id = state.run_id
        state.save(root)
        log.info("Run %s -> %s", state.run_id, state.run_dir(root))

        for step in STEP_ORDER:
            if step in steps:
                self._run_step(state, step)

        self._write_deliverables(state)
        return PipelineResult(
            run_id=state.run_id,
            brief=state.brief,
            script=state.script,
            editing=state.editing,
            seo=state.seo,
            youtube_upload_body=self._upload_body(state),
        )

    # ------------------------------------------------------------------ #
    def _run_step(self, state: PipelineState, step: Step) -> None:
        root = self.settings.output_dir
        state.mark(step, "running")
        state.save(root)
        log.info("[%s] %s is working...", step.value, AGENT_NAMES[step])
        try:
            if step is Step.SCRIPT:
                agent = self.script_agent
                state.script = agent.run(state.brief)
                state.write_artifact(root, "01_script.json", state.script)
            elif step is Step.EDITING:
                if state.script is None:
                    raise AgentFailure("orchestrator", "editing needs a script; run the script step first")
                agent = self.editing_agent
                state.editing = agent.run(state.script)
                state.write_artifact(root, "02_editing.json", state.editing)
            else:
                if state.script is None:
                    raise AgentFailure("orchestrator", "SEO needs a script (editing output is optional)")
                agent = self.seo_agent
                state.seo = agent.run(SEOInput(brief=state.brief, script=state.script, editing=state.editing))
                state.write_artifact(root, "03_seo.json", state.seo)
        except AgentFailure as e:
            state.mark(step, "failed", error=str(e))
            state.save(root)
            if e.last_output:
                (state.run_dir(root) / f"{step.value}_last_invalid_output.json").write_text(e.last_output)
            raise
        state.mark(step, "done", warnings=agent.warnings)
        state.save(root)
        for w in agent.warnings:
            log.warning("[%s] %s", step.value, w)
        log.info("[%s] %s finished", step.value, AGENT_NAMES[step])

    # ------------------------------------------------------------------ #
    def _upload_body(self, state: PipelineState) -> dict | None:
        if not state.seo:
            return None
        seo = state.seo
        return build_upload_body(
            title=seo.title_variants[seo.recommended_title_index].title,
            description=seo.description + ("\n\n" + " ".join(seo.hashtags) if seo.hashtags else ""),
            tags=seo.tags,
        )

    def _write_deliverables(self, state: PipelineState) -> None:
        d = state.run_dir(self.settings.output_dir)
        if state.editing:
            with (d / "edl.csv").open("w", newline="", encoding="utf-8") as f:
                w = csv.writer(f)
                w.writerow(["event_id", "segment_id", "track", "tc_in", "tc_out", "source",
                            "transition_in", "motion", "description"])
                for e in state.editing.edl:
                    w.writerow([e.event_id, e.segment_id, e.track.value, fmt_tc(e.start_sec), fmt_tc(e.end_sec),
                                e.source, e.transition_in.value, e.zoom_or_motion, e.description])
        body = self._upload_body(state)
        if body:
            (d / "youtube_upload_body.json").write_text(json.dumps(body, indent=2, ensure_ascii=False))
        (d / "production_pack.md").write_text(render_markdown(state), encoding="utf-8")


def render_markdown(state: PipelineState) -> str:
    out = [f"# Production Pack: {state.brief.topic}", f"Run `{state.run_id}`", ""]
    if s := state.script:
        out += [f"## 1. Script by {AGENT_NAMES[Step.SCRIPT]}: {s.working_title}", f"**Angle:** {s.angle}", "",
                "### Hook variants", *[f"{i}. {h}" for i, h in enumerate(s.hook_variants, 1)], "",
                "### Script"]
        for seg in s.segments:
            out += [f"**[{fmt_ts(seg.start_sec)}-{fmt_ts(seg.end_sec)}] {seg.type.value.upper()}: {seg.title}**",
                    seg.voiceover]
            if seg.on_screen_text:
                out.append(f"> On screen: {seg.on_screen_text}")
            out.append("")
    if e := state.editing:
        out += [f"## 2. Edit Plan by {AGENT_NAMES[Step.EDITING]}", e.edit_style_summary, "",
                f"- Color grade: {e.color_grade}", f"- Captions: {e.caption_style}", f"- Pacing: {e.pacing_notes}", "",
                "### B-roll prompts"]
        out += [f"- **{b.asset_id}** ({b.segment_id}, {b.duration_sec:g}s): {b.prompt}" for b in e.broll_prompts]
        out += ["", "### SFX cues"]
        out += [f"- {fmt_ts(c.time_sec)} {c.sfx} ({c.volume_db:g} dB): {c.purpose}" for c in e.sfx_cues]
        out += ["", "Full EDL: `edl.csv`", ""]
    if p := state.seo:
        out += [f"## 3. Packaging by {AGENT_NAMES[Step.SEO]}", "### Titles"]
        out += [f"{'⭐ ' if i == p.recommended_title_index else ''}{t.title} ({len(t.title)} chars, {t.ctr_angle})"
                for i, t in enumerate(p.title_variants)]
        out += ["", "### Description", "```", p.description, "```", "",
                "### Tags", ", ".join(p.tags), "", "### Thumbnails"]
        for t in p.thumbnail_concepts:
            out += [f"**{t.concept_name}** ({t.emotion_trigger}), text: \"{t.text_overlay}\"",
                    f"- Composition: {t.composition}", f"- Subject: {t.subject_and_expression}",
                    f"- Palette: {', '.join(t.color_palette)}", f"- Prompt: {t.image_generation_prompt}", ""]
        out += ["### Pinned comment", p.pinned_comment, ""]
    warns = [(k.value, w) for k, r in state.steps.items() for w in r.warnings]
    if warns:
        out += ["## QA warnings", *[f"- [{k}] {w}" for k, w in warns]]
    return "\n".join(out) + "\n"
