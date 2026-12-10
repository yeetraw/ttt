"""Typed contracts passed between agents.

Every agent consumes and produces Pydantic models. The same models are turned
into JSON Schemas for structured outputs and are re-validated locally, so
constraints the API cannot enforce (string length, numeric ranges, cross-field
rules) still hold.
"""

from __future__ import annotations

from enum import Enum
from typing import Literal

from pydantic import BaseModel, Field, field_validator, model_validator

# --------------------------------------------------------------------------- #
# Pipeline input
# --------------------------------------------------------------------------- #


class VideoBrief(BaseModel):
    """What the user asks for. Only ``topic`` is required."""

    topic: str = Field(min_length=3)
    niche: str = "general education"
    target_audience: str = "curious adults 18-34"
    target_length_minutes: float = Field(default=8.0, ge=1, le=60)
    tone: str = "energetic, direct, credible"
    channel_name: str = "Your Channel"
    primary_cta: str = "Subscribe for more"
    research_notes: str = ""  # filled by integrations.youtube_api when a key is set


# --------------------------------------------------------------------------- #
# Agent 1: Quill - Script & Strategy
# --------------------------------------------------------------------------- #


class SegmentType(str, Enum):
    HOOK = "hook"
    INTRO = "intro"
    BODY = "body"
    PATTERN_INTERRUPT = "pattern_interrupt"
    CTA = "cta"
    OUTRO = "outro"


class RetentionTechnique(str, Enum):
    OPEN_LOOP = "open_loop"
    CURIOSITY_GAP = "curiosity_gap"
    STAKES = "stakes"
    PAYOFF = "payoff"
    STORY = "story"
    CONTRAST = "contrast"
    SOCIAL_PROOF = "social_proof"
    VISUAL_SURPRISE = "visual_surprise"
    DIRECT_QUESTION = "direct_question"
    MID_ROLL_CTA = "mid_roll_cta"


class ScriptSegment(BaseModel):
    id: str = Field(description="Stable id, e.g. 'seg_01'.")
    type: SegmentType
    title: str = Field(description="Short internal label for the segment.")
    start_sec: float = Field(ge=0)
    end_sec: float = Field(gt=0)
    voiceover: str = Field(description="Exact words to be spoken.")
    on_screen_text: str = Field(default="", description="Kinetic text / lower-third copy, empty if none.")
    retention_techniques: list[RetentionTechnique] = Field(default_factory=list)
    delivery_notes: str = Field(default="", description="Pacing, emphasis, energy.")

    @model_validator(mode="after")
    def _ordered(self) -> "ScriptSegment":
        if self.end_sec <= self.start_sec:
            raise ValueError(f"{self.id}: end_sec must be greater than start_sec")
        return self


class ScriptOutput(BaseModel):
    working_title: str
    angle: str = Field(description="The unique angle / promise of the video in one sentence.")
    target_viewer_outcome: str = Field(description="What the viewer can do or knows after watching.")
    hook_variants: list[str] = Field(min_length=3, max_length=3, description="Three alternative 0-30s hook scripts.")
    segments: list[ScriptSegment] = Field(min_length=4)
    total_duration_sec: float = Field(gt=0)
    key_points: list[str] = Field(min_length=3, description="Value-dense takeaways, used later for SEO.")
    primary_keywords: list[str] = Field(min_length=3, description="Search terms the script naturally covers.")

    @field_validator("segments")
    @classmethod
    def _structure(cls, segs: list[ScriptSegment]) -> list[ScriptSegment]:
        if segs[0].type != SegmentType.HOOK:
            raise ValueError("first segment must be type 'hook'")
        if segs[0].start_sec != 0 or segs[0].end_sec > 30:
            raise ValueError("hook must start at 0s and end by 30s")
        if not any(s.type == SegmentType.CTA for s in segs):
            raise ValueError("script needs at least one 'cta' segment")
        for prev, cur in zip(segs, segs[1:]):
            if abs(cur.start_sec - prev.end_sec) > 0.51:
                raise ValueError(f"gap/overlap between {prev.id} and {cur.id}; segments must be contiguous")
        return segs

    @model_validator(mode="after")
    def _interrupt_cadence(self) -> "ScriptOutput":
        """Pattern interrupts must land at least every 90s after the hook."""
        marks = [0.0] + [
            s.start_sec for s in self.segments if s.type == SegmentType.PATTERN_INTERRUPT
        ] + [self.total_duration_sec]
        # The last ~45s (CTA/outro) are exempt from the cadence rule.
        end_check = max(self.total_duration_sec - 45, 0)
        for a, b in zip(marks, marks[1:]):
            if a < end_check and (min(b, end_check) - a) > 90.5:
                raise ValueError(
                    f"no pattern interrupt between {a:.0f}s and {b:.0f}s; need one every 60-90s"
                )
        if abs(self.segments[-1].end_sec - self.total_duration_sec) > 1:
            raise ValueError("total_duration_sec must equal the last segment's end_sec")
        return self


# --------------------------------------------------------------------------- #
# Agent 2: Reel - Video Editing & Assets
# --------------------------------------------------------------------------- #


class TrackType(str, Enum):
    A_ROLL = "a_roll"
    B_ROLL = "b_roll"
    GRAPHIC = "graphic"
    TEXT = "text"
    MUSIC = "music"
    SFX = "sfx"


class TransitionType(str, Enum):
    CUT = "cut"
    J_CUT = "j_cut"
    L_CUT = "l_cut"
    JUMP_CUT = "jump_cut"
    MATCH_CUT = "match_cut"
    WHIP_PAN = "whip_pan"
    ZOOM_PUNCH = "zoom_punch"
    CROSS_DISSOLVE = "cross_dissolve"
    GLITCH = "glitch"
    WIPE = "wipe"


class EDLEvent(BaseModel):
    event_id: str = Field(description="Sequential id like 'ev_001'.")
    segment_id: str = Field(description="ScriptSegment.id this event belongs to.")
    track: TrackType
    start_sec: float = Field(ge=0)
    end_sec: float = Field(gt=0)
    source: str = Field(description="Clip name, asset id (e.g. 'broll_03'), or 'camera_A'.")
    description: str
    transition_in: TransitionType = TransitionType.CUT
    zoom_or_motion: str = Field(default="", description="e.g. '110% punch-in', 'slow push', ''.")


class BRollPrompt(BaseModel):
    asset_id: str = Field(description="e.g. 'broll_01'; referenced by EDL events.")
    segment_id: str
    prompt: str = Field(description="Detailed text-to-image/video generation prompt.")
    negative_prompt: str = ""
    style: str = Field(description="Look, lens, lighting, color grade.")
    duration_sec: float = Field(gt=0, le=20)
    aspect_ratio: Literal["16:9", "9:16", "1:1"] = "16:9"
    stock_search_terms: list[str] = Field(default_factory=list, description="Fallback stock-footage queries.")


class SFXCue(BaseModel):
    cue_id: str
    time_sec: float = Field(ge=0)
    sfx: str = Field(description="e.g. 'whoosh', 'riser', 'bass drop', 'record scratch'.")
    purpose: str
    volume_db: float = Field(default=-12, ge=-40, le=0)


class MusicCue(BaseModel):
    start_sec: float = Field(ge=0)
    end_sec: float = Field(gt=0)
    mood: str
    bpm_range: str = Field(description="e.g. '90-110'.")
    notes: str = Field(default="", description="Ducking, drops, stops for emphasis.")


class EditingOutput(BaseModel):
    edit_style_summary: str
    edl: list[EDLEvent] = Field(min_length=1)
    broll_prompts: list[BRollPrompt] = Field(min_length=1)
    sfx_cues: list[SFXCue] = Field(default_factory=list)
    music_cues: list[MusicCue] = Field(default_factory=list)
    color_grade: str
    caption_style: str
    pacing_notes: str

    @model_validator(mode="after")
    def _refs(self) -> "EditingOutput":
        ids = {b.asset_id for b in self.broll_prompts}
        missing = sorted(
            {e.source for e in self.edl if e.track == TrackType.B_ROLL and e.source not in ids}
        )
        if missing:
            raise ValueError(f"EDL b_roll events reference unknown asset_ids: {missing}")
        for e in self.edl:
            if e.end_sec <= e.start_sec:
                raise ValueError(f"{e.event_id}: end_sec must be greater than start_sec")
        return self


# --------------------------------------------------------------------------- #
# Agent 3: Beacon - SEO & Packaging
# --------------------------------------------------------------------------- #


class TitleVariant(BaseModel):
    title: str = Field(max_length=50, description="Under 50 characters, no clickbait lies.")
    ctr_angle: str = Field(description="e.g. 'curiosity gap', 'number + outcome', 'negativity'.")
    predicted_ctr_rank: int = Field(ge=1, le=10, description="1 = strongest.")


class Chapter(BaseModel):
    timestamp: str = Field(description="'MM:SS' or 'H:MM:SS'; first chapter must be 00:00.")
    label: str


class ThumbnailConcept(BaseModel):
    concept_name: str
    composition: str = Field(description="Layout, rule of thirds, subject placement, depth.")
    subject_and_expression: str
    background: str
    text_overlay: str = Field(description="Max ~4 words; must not repeat the title.")
    text_style: str = Field(description="Font weight, color, stroke, placement.")
    color_palette: list[str] = Field(min_length=2, description="Hex codes.")
    emotion_trigger: str = Field(description="e.g. 'shock', 'curiosity', 'FOMO', 'triumph'.")
    image_generation_prompt: str
    pairs_with_title_index: int = Field(ge=0, description="Index into title_variants.")


class SEOOutput(BaseModel):
    title_variants: list[TitleVariant] = Field(min_length=5, max_length=10)
    recommended_title_index: int = Field(ge=0)
    description: str = Field(description="Full YouTube description, including the chapter block.")
    chapters: list[Chapter] = Field(min_length=3)
    tags: list[str] = Field(min_length=10, max_length=40)
    hashtags: list[str] = Field(min_length=1, max_length=3)
    thumbnail_concepts: list[ThumbnailConcept] = Field(min_length=3, max_length=3)
    pinned_comment: str
    end_screen_strategy: str

    @model_validator(mode="after")
    def _checks(self) -> "SEOOutput":
        if self.recommended_title_index >= len(self.title_variants):
            raise ValueError("recommended_title_index out of range")
        if self.chapters[0].timestamp not in {"00:00", "0:00", "0:00:00"}:
            raise ValueError("first chapter must start at 00:00")
        if sum(len(t) for t in self.tags) + len(self.tags) > 500:
            raise ValueError("tags exceed YouTube's 500-character total limit")
        if len(self.description) > 5000:
            raise ValueError("description exceeds YouTube's 5000-character limit")
        for t in self.thumbnail_concepts:
            if t.pairs_with_title_index >= len(self.title_variants):
                raise ValueError(f"thumbnail '{t.concept_name}' pairs with a missing title")
        return self


# --------------------------------------------------------------------------- #
# Pipeline result
# --------------------------------------------------------------------------- #


class PipelineResult(BaseModel):
    run_id: str
    brief: VideoBrief
    script: ScriptOutput | None = None
    editing: EditingOutput | None = None
    seo: SEOOutput | None = None
    youtube_upload_body: dict | None = None
