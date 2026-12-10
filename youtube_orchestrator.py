#!/usr/bin/env python3
"""Master orchestrator / CLI for the Studio Crew.

The crew:
    Quill   Script & Strategy        topic  -> 01_script.json
    Reel    Video Editing & Assets   script -> 02_editing.json, edl.csv
    Beacon  SEO & Packaging          script -> 03_seo.json, youtube_upload_body.json

Together (default):
    python youtube_orchestrator.py "how compound interest actually works"

Separately:
    python youtube_orchestrator.py --crew                                   # who's on the crew
    python youtube_orchestrator.py --agent quill "sourdough for beginners"  # script only
    python youtube_orchestrator.py --agent reel --run-id <run_id>           # edit plan for that script
    python youtube_orchestrator.py --agent reel --script my_script.json     # ...or from a file
    python youtube_orchestrator.py --agent beacon --run-id <run_id>         # packaging only
    python youtube_orchestrator.py --agent quill,beacon "topic"             # any subset

Other:
    python youtube_orchestrator.py "topic" --provider gemini                # free Gemini tier
    python youtube_orchestrator.py "topic" --mock                           # offline, no API calls
    python youtube_orchestrator.py --resume <run_id> [--from-step reel]
"""

from __future__ import annotations

import argparse
import logging
import sys
from dataclasses import replace
from pathlib import Path

from pydantic import ValidationError

from yt_agents import (
    ROSTER,
    AgentFailure,
    EditingOutput,
    LLMBackend,
    LLMError,
    PipelineResult,
    ScriptOutput,
    Settings,
    StudioCrew,
    VideoBrief,
    YouTubeOrchestrator,
    make_backend,
    render_markdown,
    resolve,
)

log = logging.getLogger("orchestrator")

__all__ = ["YouTubeOrchestrator", "StudioCrew", "render_markdown", "main"]


def print_crew() -> None:
    print(f"\n{StudioCrew.name}\n")
    for i, m in enumerate(ROSTER.values(), 1):
        print(f"  {i}. {m.name:<7} {m.title}")
        print(f"     {m.tagline}")
        print(f"     works from: {m.needs}")
        print(f"     delivers:   {m.delivers}\n")
    print("Together:  python youtube_orchestrator.py \"your topic\"")
    print("Solo:      python youtube_orchestrator.py --agent <quill|reel|beacon> ...\n")


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(
        description="YouTube Automation Agent: the Studio Crew (Quill, Reel, Beacon)",
        epilog="Run with --crew to see who does what.",
    )
    p.add_argument("topic", nargs="?", help="Video topic / prompt")
    p.add_argument("--length", type=float, default=8.0, help="Target length in minutes (default 8)")
    p.add_argument("--niche", default="general education")
    p.add_argument("--audience", default="curious adults 18-34")
    p.add_argument("--tone", default="energetic, direct, credible")
    p.add_argument("--channel", default="Your Channel")
    p.add_argument("--cta", default="Subscribe for more")
    p.add_argument("--brief-file", type=Path, help="JSON file matching the VideoBrief schema")
    p.add_argument("--crew", action="store_true", help="List the crew members and exit")
    p.add_argument("-a", "--agent", metavar="NAMES",
                   help="Run only these members, comma-separated: quill, reel, beacon")
    p.add_argument("--run-id", metavar="RUN_ID", help="Solo work: take inputs from this earlier run")
    p.add_argument("--script", type=Path, help="Solo work: script JSON (Quill's 01_script.json format)")
    p.add_argument("--editing", type=Path, help="Solo work: edit plan JSON (Reel's 02_editing.json format)")
    p.add_argument("--resume", metavar="RUN_ID", help="Resume an existing run with the whole crew")
    p.add_argument("--from-step", metavar="MEMBER",
                   help="With --resume: redo from this member (quill/reel/beacon or script/editing/seo)")
    p.add_argument("--mock", action="store_true", help="Offline run with deterministic mock outputs")
    p.add_argument("--provider", choices=["claude", "gemini"],
                   help="AI service to use (default: whichever key is set, Claude first)")
    p.add_argument("--model", help="Override the model id (Claude or Gemini)")
    p.add_argument("--effort", choices=["low", "medium", "high", "xhigh", "max"], help="Claude effort level")
    p.add_argument("--output-dir", type=Path)
    p.add_argument("-v", "--verbose", action="store_true")
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    logging.basicConfig(level=logging.DEBUG if args.verbose else logging.INFO,
                        format="%(asctime)s %(levelname)-7s %(name)s: %(message)s", datefmt="%H:%M:%S")
    for noisy in ("httpx", "httpx2", "anthropic"):
        logging.getLogger(noisy).setLevel(logging.WARNING)

    if args.crew:
        print_crew()
        return 0

    settings = Settings()
    if args.mock:
        settings = replace(settings, provider="mock")
    elif args.provider:
        settings = replace(settings, provider=args.provider)
    if args.model:
        key = "gemini_model" if settings.provider == "gemini" else "model"
        settings = replace(settings, **{key: args.model})
    overrides = {k: v for k, v in {"effort": args.effort, "output_dir": args.output_dir}.items() if v}
    settings = replace(settings, **overrides)

    crew: StudioCrew | None = None
    try:
        if args.agent:  # check names before anything else
            for m in args.agent.split(","):
                if m.strip():
                    resolve(m)
        brief = _brief_from_args(args)
        backend: LLMBackend = make_backend(settings)
        log.info("AI provider: %s%s", settings.provider,
                 f" ({settings.gemini_model})" if settings.provider == "gemini" else "")
        crew = StudioCrew(backend, settings)

        if args.resume:
            result = crew.resume(args.resume, from_member=args.from_step)
        elif args.agent:
            members = [m for m in args.agent.split(",") if m.strip()]
            result = crew.assign_many(
                members,
                brief=brief,
                script=ScriptOutput.model_validate_json(args.script.read_text()) if args.script else None,
                editing=EditingOutput.model_validate_json(args.editing.read_text()) if args.editing else None,
                run_id=args.run_id,
            )
        else:
            if brief is None:
                build_parser().error("give a topic, --brief-file, --agent, --resume RUN_ID, or --crew")
            result = crew.work_together(brief)
    except KeyError as e:
        log.error("%s", e.args[0])
        return 2
    except ValidationError as e:
        log.error("Invalid input: %s", "; ".join(
            f"{'.'.join(map(str, x['loc'])) or 'input'}: {x['msg']}" for x in e.errors()))
        return 2
    except LLMError as e:
        log.error("%s", e)
        return 2
    except AgentFailure as e:
        log.error("%s", e)
        if crew and crew.current_run_id:
            log.error("Fix the issue and resume with: python youtube_orchestrator.py --resume %s",
                      crew.current_run_id)
        return 1
    except FileNotFoundError as e:
        log.error("File or run not found: %s", e.filename)
        return 1

    run_dir = settings.output_dir / result.run_id
    print(f"\n✅ Done: {run_dir}")
    _print_summary(result)
    if result.seo:
        best = result.seo.title_variants[result.seo.recommended_title_index].title
        print(f"   Recommended title: {best}")
    print(f"   Run id:            {result.run_id}")
    print(f"   Production pack:   {run_dir / 'production_pack.md'}")
    return 0


def _brief_from_args(args: argparse.Namespace) -> VideoBrief | None:
    if args.brief_file:
        return VideoBrief.model_validate_json(args.brief_file.read_text())
    if args.topic:
        return VideoBrief(topic=args.topic, niche=args.niche, target_audience=args.audience,
                          target_length_minutes=args.length, tone=args.tone,
                          channel_name=args.channel, primary_cta=args.cta)
    return None


def _print_summary(result: PipelineResult) -> None:
    done = {"quill": result.script, "reel": result.editing, "beacon": result.seo}
    print("   " + "  ".join(f"{ROSTER[k].name}: {'✔' if v else '–'}" for k, v in done.items()))


if __name__ == "__main__":
    sys.exit(main())
