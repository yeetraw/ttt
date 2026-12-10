"""Agent 2 - Reel (Video Editing & Assets): EDL, B-roll prompts, transitions, SFX, music."""

from __future__ import annotations

from typing import Any

from .base import BaseAgent, dump
from .schemas import EditingOutput, ScriptOutput, SegmentType, TrackType


class VideoEditingAgent(BaseAgent[ScriptOutput, EditingOutput]):
    codename = "Reel"
    title = "Video Editing & Assets"
    tagline = "Turns a script into an EDL, B-roll prompts, transitions, SFX and music cues."
    name = "video_editing"
    output_model = EditingOutput

    @property
    def system_prompt(self) -> str:
        return (
            "You are a YouTube video editor and post-production supervisor. You turn a timed "
            "script into an edit plan another editor can execute without asking questions.\n\n"
            "Principles:\n"
            "- Never let the frame sit unchanged for more than ~4-6 seconds in the hook and ~8-10 "
            "seconds in the body: alternate A-roll, B-roll, graphics, punch-ins.\n"
            "- Every pattern_interrupt segment gets a distinct visual + SFX treatment (zoom punch, "
            "whip pan, glitch, record scratch, freeze frame, meme insert).\n"
            "- B-roll prompts are production-ready for text-to-video/image models: subject, action, "
            "setting, camera move, lens, lighting, mood, color grade. Include negative prompts and "
            "stock-footage search terms as a fallback.\n"
            "- SFX support meaning (whoosh on transitions, riser before reveals, hit on key numbers) "
            "and sit under the voice (-12 to -24 dB typical).\n"
            "- Music: mood shifts follow the script's emotional arc; duck under voice; drop out "
            "for emphasis right before a payoff."
        )

    def build_prompt(self, script: ScriptOutput) -> str:
        interrupts = [s.id for s in script.segments if s.type == SegmentType.PATTERN_INTERRUPT]
        return (
            "<script>\n"
            f"{dump(script)}\n"
            "</script>\n\n"
            "Create the complete edit plan as JSON.\n"
            "Rules the output is checked against:\n"
            f"- The EDL covers 0 to {script.total_duration_sec:g}s; every event's segment_id is a "
            "script segment id and its times fall inside that segment.\n"
            "- An a_roll (camera_A) or graphic event exists for every segment; b_roll events use "
            "source = an asset_id from broll_prompts (e.g. 'broll_01').\n"
            f"- Pattern interrupt segments {interrupts} each get at least one sfx cue and a "
            "non-'cut' transition.\n"
            "- event_id values are 'ev_001', 'ev_002', ...; cue_id values are 'sfx_01', ...\n"
            "- Use on_screen_text from the script for text-track events."
        )

    def build_context(self, script: ScriptOutput) -> dict[str, Any]:
        return {"script": script}

    def post_process(self, out: EditingOutput, script: ScriptOutput) -> EditingOutput:
        seg_bounds = {s.id: (s.start_sec, s.end_sec) for s in script.segments}
        unknown = sorted({e.segment_id for e in out.edl if e.segment_id not in seg_bounds})
        if unknown:
            self.warnings.append(f"EDL references unknown segment ids: {unknown}")
        for e in out.edl:
            b = seg_bounds.get(e.segment_id)
            if b and (e.start_sec < b[0] - 0.5 or e.end_sec > b[1] + 0.5):
                self.warnings.append(f"{e.event_id} ({e.start_sec}-{e.end_sec}s) spills outside {e.segment_id}.")
        covered = {e.segment_id for e in out.edl if e.track in (TrackType.A_ROLL, TrackType.GRAPHIC, TrackType.B_ROLL)}
        missing = [s for s in seg_bounds if s not in covered]
        if missing:
            self.warnings.append(f"Segments with no picture events: {missing}")
        # Keep deterministic ordering for downstream tooling.
        out.edl.sort(key=lambda e: (e.start_sec, e.track.value))
        out.sfx_cues.sort(key=lambda c: c.time_sec)
        return out
