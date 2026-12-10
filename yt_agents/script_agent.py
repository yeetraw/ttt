"""Agent 1 - Quill (Script & Strategy): retention-engineered scripts."""

from __future__ import annotations

from typing import Any

from integrations.timing import spoken_seconds

from .base import BaseAgent
from .schemas import ScriptOutput, SegmentType, VideoBrief


class ScriptStrategyAgent(BaseAgent[VideoBrief, ScriptOutput]):
    codename = "Quill"
    title = "Script & Strategy"
    tagline = "Writes retention-engineered scripts: hooks, value-dense segments, pattern interrupts, CTAs."
    name = "script_strategy"
    output_model = ScriptOutput

    @property
    def system_prompt(self) -> str:
        return (
            "You are a senior YouTube scriptwriter and retention strategist. You write scripts "
            "that are spoken aloud by a single host, and you design every second around audience "
            "retention while staying accurate and honest: the video must deliver what the hook "
            "promises.\n\n"
            "How you build a script:\n"
            "- Hook (0-30s): open mid-action or with a bold, specific claim; establish stakes; "
            "open a loop that is only closed later in the video. No greetings, no channel intro, "
            "no 'in this video'.\n"
            "- Body: value-dense segments. Each one delivers a concrete insight, example, number or "
            "step, then bridges to the next with a reason to keep watching.\n"
            "- Pattern interrupts: insert a dedicated 'pattern_interrupt' segment every 60-90 "
            "seconds (a visual surprise, a direct question, a quick story, a contrast, a myth-bust). "
            "They are short (5-15s) and change the energy.\n"
            "- CTA: one mid-roll soft CTA tied to value, and a strong closing CTA that points to a "
            "specific next video or action, not just 'like and subscribe'.\n"
            "- Write voiceover the way people talk: short sentences, second person, concrete nouns.\n"
            "- Segment durations must match the spoken word count at roughly "
            f"{self.settings.words_per_minute} words per minute."
        )

    def build_prompt(self, brief: VideoBrief) -> str:
        target = int(brief.target_length_minutes * 60)
        research = (
            f"\n<competitor_research>\n{brief.research_notes}\n</competitor_research>\n"
            if brief.research_notes
            else ""
        )
        return (
            "<brief>\n"
            f"Topic: {brief.topic}\n"
            f"Niche: {brief.niche}\n"
            f"Audience: {brief.target_audience}\n"
            f"Target length: {target} seconds ({brief.target_length_minutes:g} min)\n"
            f"Tone: {brief.tone}\n"
            f"Channel: {brief.channel_name}\n"
            f"Primary CTA: {brief.primary_cta}\n"
            "</brief>\n"
            f"{research}\n"
            "Write the full script as JSON.\n"
            "Rules the output is checked against:\n"
            "- segments[0] is type 'hook', starts at 0 and ends by 30s.\n"
            "- Segments are contiguous: each start_sec equals the previous end_sec.\n"
            "- A 'pattern_interrupt' segment starts at least every 90s (the final 45s are exempt).\n"
            "- At least one 'cta' segment; the last segment is 'cta' or 'outro'.\n"
            f"- total_duration_sec equals the last end_sec and is within 10% of {target}.\n"
            "- hook_variants has exactly 3 alternative hooks (different strategies).\n"
            "- Segment ids are 'seg_01', 'seg_02', ..."
        )

    def build_context(self, brief: VideoBrief) -> dict[str, Any]:
        return {"brief": brief}

    def post_process(self, out: ScriptOutput, brief: VideoBrief) -> ScriptOutput:
        target = brief.target_length_minutes * 60
        if abs(out.total_duration_sec - target) / target > 0.15:
            self.warnings.append(
                f"Script runs {out.total_duration_sec:.0f}s vs target {target:.0f}s."
            )
        wpm = self.settings.words_per_minute
        for seg in out.segments:
            est = spoken_seconds(seg.voiceover, wpm)
            dur = seg.end_sec - seg.start_sec
            if dur >= 8 and (est < dur * 0.6 or est > dur * 1.4):
                self.warnings.append(
                    f"{seg.id}: {dur:.0f}s slot but ~{est:.0f}s of voiceover at {wpm} wpm."
                )
        if out.segments[-1].type not in (SegmentType.CTA, SegmentType.OUTRO):
            self.warnings.append("Last segment is not a CTA/outro.")
        return out
