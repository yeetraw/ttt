"""Deterministic, schema-valid outputs for offline runs (``--mock``) and tests."""

from __future__ import annotations

from typing import Any, Callable

from .schemas import ScriptOutput, VideoBrief


def _script(ctx: dict[str, Any]) -> dict[str, Any]:
    brief: VideoBrief = ctx["brief"]
    topic = brief.topic
    total = int(brief.target_length_minutes * 60)
    segs: list[dict[str, Any]] = [
        dict(id="seg_01", type="hook", title="Hook", start_sec=0, end_sec=25,
             voiceover=f"Most people get {topic} completely wrong, and it is costing them. "
                       "In the next few minutes I'll show you the one shift that changes everything, "
                       "and the mistake at the end almost nobody notices.",
             on_screen_text="You're doing it wrong", retention_techniques=["open_loop", "stakes"],
             delivery_notes="Fast, confident, lean into camera."),
    ]
    t, i, body_n, since_interrupt = 25, 2, 1, 25
    while t < total - 40:
        if since_interrupt >= 50:
            end = t + 10
            segs.append(dict(id=f"seg_{i:02d}", type="pattern_interrupt", title="Quick check",
                             start_sec=t, end_sec=end,
                             voiceover="Quick question: which of these have you tried? Comment the number.",
                             on_screen_text="Which one?", retention_techniques=["direct_question"],
                             delivery_notes="Drop energy, then snap back."))
            since_interrupt = 0
        else:
            end = min(t + 30, total - 40)
            segs.append(dict(id=f"seg_{i:02d}", type="body", title=f"Key idea {body_n}",
                             start_sec=t, end_sec=end,
                             voiceover=f"Key idea {body_n} about {topic}: start small, measure, and "
                                       "adjust every week. Here is a concrete example you can copy today. "
                                       "First, pick one variable. Second, track it for seven days. "
                                       "Third, change only that one thing and compare the results honestly.",
                             on_screen_text=f"Step {body_n}", retention_techniques=["payoff", "curiosity_gap"]))
            since_interrupt += end - t
            body_n += 1
        t, i = end, i + 1
    segs.append(dict(id=f"seg_{i:02d}", type="cta", title="Next step", start_sec=t, end_sec=total,
                     voiceover=f"{brief.primary_cta}. And watch this next video, because it solves the "
                               "mistake I promised at the start. I'll see you there.",
                     on_screen_text="Watch next", retention_techniques=["payoff"]))
    return dict(
        working_title=f"The Truth About {topic.title()}",
        angle=f"A practical, myth-busting guide to {topic}.",
        target_viewer_outcome=f"Viewer can apply a simple weekly system for {topic}.",
        hook_variants=[segs[0]["voiceover"], f"I tested {topic} for 30 days. Here's what happened.",
                       f"Stop. Before you try {topic}, watch this."],
        segments=segs,
        total_duration_sec=total,
        key_points=["Start small", "Measure weekly", "Change one variable at a time"],
        primary_keywords=[topic, f"{topic} tips", f"how to {topic}"],
    )


def _editing(ctx: dict[str, Any]) -> dict[str, Any]:
    script: ScriptOutput = ctx["script"]
    edl, broll, sfx, n = [], [], [], 1
    for k, seg in enumerate(script.segments, start=1):
        mid = round((seg.start_sec + seg.end_sec) / 2, 2)
        aid = f"broll_{k:02d}"
        is_pi = seg.type.value == "pattern_interrupt"
        edl.append(dict(event_id=f"ev_{n:03d}", segment_id=seg.id, track="a_roll", start_sec=seg.start_sec,
                        end_sec=mid, source="camera_A", description="Host to camera",
                        transition_in="zoom_punch" if is_pi else "cut", zoom_or_motion="110% punch-in" if is_pi else ""))
        edl.append(dict(event_id=f"ev_{n + 1:03d}", segment_id=seg.id, track="b_roll", start_sec=mid,
                        end_sec=seg.end_sec, source=aid, description=f"Illustrates: {seg.title}",
                        transition_in="whip_pan" if is_pi else "j_cut"))
        n += 2
        broll.append(dict(asset_id=aid, segment_id=seg.id,
                          prompt=f"Cinematic close-up illustrating '{seg.title}', shallow depth of field, "
                                 "slow dolly in, soft window light, 35mm lens",
                          negative_prompt="text, watermark, distorted hands", style="Warm, high-contrast grade",
                          duration_sec=min(max(seg.end_sec - mid, 1), 20), stock_search_terms=[seg.title]))
        if is_pi or seg.type.value == "hook":
            sfx.append(dict(cue_id=f"sfx_{len(sfx) + 1:02d}", time_sec=seg.start_sec,
                            sfx="whoosh" if is_pi else "riser", purpose="Mark the energy change", volume_db=-14))
    return dict(
        edit_style_summary="Fast-paced talking head with frequent B-roll and punch-ins.",
        edl=edl, broll_prompts=broll, sfx_cues=sfx,
        music_cues=[dict(start_sec=0, end_sec=script.total_duration_sec, mood="driving, optimistic",
                         bpm_range="100-115", notes="Duck -18 dB under VO; drop out before payoffs.")],
        color_grade="Teal-orange, lifted blacks", caption_style="Bold white, yellow keyword highlight",
        pacing_notes="Cut every 3-5s in the hook, 6-8s in the body.",
    )


def _seo(ctx: dict[str, Any]) -> dict[str, Any]:
    brief: VideoBrief = ctx["brief"]
    t = brief.topic
    chapters = [c.model_dump() for c in ctx["chapters"]]
    chapter_block = "\n".join(f"{c['timestamp']} {c['label']}" for c in chapters)
    titles = [
        (f"{t.title()}: You're Doing It Wrong", "negativity"),
        (f"The {t.title()} Mistake Nobody Sees", "curiosity gap"),
        (f"3 {t.title()} Rules That Work", "number + outcome"),
        (f"How to Master {t.title()}", "how-to"),
        (f"I Tried {t.title()} for 30 Days", "challenge"),
    ]
    variants = [dict(title=x[:50], ctr_angle=a, predicted_ctr_rank=k) for k, (x, a) in enumerate(titles, 1)]
    return dict(
        title_variants=variants,
        recommended_title_index=0,
        description=(f"{t.title()} made simple: the one shift that changes your results.\n\n"
                     f"In this video you'll learn a practical, weekly system for {t}.\n\n"
                     f"Chapters\n{chapter_block}\n\nResources\n[LINK: free checklist]\n\n"
                     f"{brief.primary_cta}!"),
        chapters=chapters,
        tags=[t, f"{t} tips", f"how to {t}", f"{t} for beginners", f"{t} mistakes", f"{t} guide",
              f"best {t} strategy", f"{t} 2026", f"{t} explained", f"learn {t}"],
        hashtags=[f"#{t.replace(' ', '')}"],
        thumbnail_concepts=[
            dict(concept_name=n, composition="Face right third, object left, big text top-left",
                 subject_and_expression=e, background="Blurred desk, bright gradient",
                 text_overlay=txt, text_style="Heavy sans, yellow on black stroke",
                 color_palette=["#FFD400", "#111111"], emotion_trigger=emo,
                 image_generation_prompt=f"YouTube thumbnail, {e}, about {t}", pairs_with_title_index=k)
            for k, (n, e, txt, emo) in enumerate([
                ("Shock", "host gasping at a red X", "STOP THIS", "shock"),
                ("Mystery", "host pointing at blurred object", "THE MISTAKE", "curiosity"),
                ("Win", "host smiling with green check", "IT WORKS", "triumph"),
            ])
        ],
        pinned_comment="Which tip will you try first? Reply with the number!",
        end_screen_strategy="Point to the follow-up video in the final 20s; subscribe element left.",
    )


BUILDERS: dict[str, Callable[[dict[str, Any]], dict[str, Any]]] = {
    "ScriptOutput": _script,
    "EditingOutput": _editing,
    "SEOOutput": _seo,
}
