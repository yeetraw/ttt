"""Agent 3 - Beacon (SEO & Packaging): titles, description, tags, thumbnails."""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from integrations.timing import fmt_ts

from .base import BaseAgent, dump
from .schemas import (
    Chapter,
    EditingOutput,
    ScriptOutput,
    SegmentType,
    SEOOutput,
    VideoBrief,
)


@dataclass
class SEOInput:
    brief: VideoBrief
    script: ScriptOutput
    editing: EditingOutput | None = None  # optional: Beacon can work from the script alone


def chapters_from_script(script: ScriptOutput) -> list[Chapter]:
    """Chapter candidates = hook + each body/cta segment (interrupts are folded in)."""
    chapters: list[Chapter] = []
    for seg in script.segments:
        if seg.type in (SegmentType.PATTERN_INTERRUPT, SegmentType.INTRO):
            continue
        if seg.type == SegmentType.HOOK:
            chapters.append(Chapter(timestamp="00:00", label="Intro"))
            continue
        # YouTube requires chapters >= 10s apart.
        if chapters and _secs(chapters[-1].timestamp) + 10 > seg.start_sec:
            continue
        chapters.append(Chapter(timestamp=fmt_ts(seg.start_sec), label=seg.title))
    return chapters


def _secs(ts: str) -> int:
    total = 0
    for p in (int(x) for x in ts.split(":")):
        total = total * 60 + p
    return total


class SEOPackagingAgent(BaseAgent[SEOInput, SEOOutput]):
    codename = "Beacon"
    title = "SEO & Packaging"
    tagline = "Packages the video: titles under 50 chars, description, tags, thumbnail concepts."
    name = "seo_packaging"
    output_model = SEOOutput

    @property
    def system_prompt(self) -> str:
        return (
            "You are a YouTube packaging strategist (titles, thumbnails, metadata). You optimize "
            "for click-through rate AND satisfied viewers: packaging must be truthful to the "
            "video, because misleading packaging tanks retention and recommendations.\n\n"
            "- Titles: under 50 characters, front-load the hook word, one clear promise, varied "
            "angles (curiosity gap, number + outcome, negativity/avoid-mistake, how-to, "
            "challenge/identity). Title and thumbnail text must complement, never repeat, each other.\n"
            "- Description: first 2 lines carry the primary keyword and the promise (they show in "
            "search). Then a keyword-rich summary written for humans, a chapter block, resource "
            "placeholders like [LINK: ...], and a CTA. No keyword stuffing lists.\n"
            "- Tags: primary keyword first, then variations, long-tail phrases, and related topics.\n"
            "- Thumbnails: one focal subject, readable at 120px wide, max ~4 words of text, high "
            "contrast, a clear emotion. Describe composition precisely enough for a designer or "
            "image model."
        )

    def build_prompt(self, inp: SEOInput) -> str:
        chapters = chapters_from_script(inp.script)
        chapter_block = "\n".join(f"{c.timestamp} {c.label}" for c in chapters)
        if inp.editing:
            style = f"{inp.editing.edit_style_summary}\nColor grade: {inp.editing.color_grade}"
        else:
            style = "No edit plan yet: infer a fitting visual style from the script."
        return (
            "<brief>\n"
            f"Topic: {inp.brief.topic}\nAudience: {inp.brief.target_audience}\n"
            f"Channel: {inp.brief.channel_name}\nPrimary CTA: {inp.brief.primary_cta}\n"
            "</brief>\n\n"
            "<script>\n"
            f"{dump(inp.script)}\n"
            "</script>\n\n"
            f"<visual_style>\n{style}\n</visual_style>\n\n"
            "<chapter_candidates>\n"
            f"{chapter_block}\n"
            "</chapter_candidates>\n\n"
            "Create the packaging as JSON.\n"
            "Rules the output is checked against:\n"
            "- 5-10 title_variants, every title 50 characters or fewer; rank them with "
            "predicted_ctr_rank (1 = best) and set recommended_title_index.\n"
            "- chapters: start from the candidates (you may rename labels for SEO; keep timestamps; "
            "first is 00:00). Put the same chapter lines inside the description under a "
            "'Chapters' heading.\n"
            "- description <= 5000 characters; include [LINK: ...] placeholders for resources.\n"
            "- 10-40 tags, total under 500 characters; 1-3 hashtags starting with '#'.\n"
            "- Exactly 3 thumbnail_concepts with different emotion triggers, each paired to a title "
            "via pairs_with_title_index."
        )

    def build_context(self, inp: SEOInput) -> dict[str, Any]:
        return {"brief": inp.brief, "script": inp.script, "chapters": chapters_from_script(inp.script)}

    def post_process(self, out: SEOOutput, inp: SEOInput) -> SEOOutput:
        out.hashtags = [h if h.startswith("#") else f"#{h}" for h in (x.replace(" ", "") for x in out.hashtags)]
        # De-duplicate tags case-insensitively, preserving order.
        seen: set[str] = set()
        out.tags = [t for t in out.tags if not (t.lower() in seen or seen.add(t.lower()))]
        # (Titles are not re-sorted: thumbnail concepts reference them by index.)
        for c in out.chapters:
            if c.timestamp not in out.description:
                self.warnings.append("Description is missing one or more chapter timestamps.")
                break
        if out.chapters and _secs(out.chapters[-1].timestamp) > inp.script.total_duration_sec:
            self.warnings.append("A chapter timestamp is past the end of the video.")
        return out
