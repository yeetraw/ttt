# YouTube Automation Agent

The **Studio Crew** is three agents that turn one topic into a ready-to-produce video package. They can work as a group or on their own.

```
topic ──► Quill ──► Reel ──► Beacon ──► production pack
          script    edit plan  titles, description, tags, thumbnails
```

| Agent | Produces |
|---|---|
| **Quill**: Script & Strategy (`yt_agents/script_agent.py`) | A 0–30s hook plus 3 alternative hooks, timed segments that run back to back, pattern interrupts at least every 90s, mid-roll and closing CTAs, key points and keywords |
| **Reel**: Video Editing & Assets (`yt_agents/editing_agent.py`) | An EDL (tracks, timecodes, transitions, motion), B-roll generation prompts with negative prompts and stock-footage fallbacks, SFX cues, music cues, color grade, caption style |
| **Beacon**: SEO & Packaging (`yt_agents/seo_agent.py`) | 5–10 titles of 50 characters or fewer, a description with chapters, tags, hashtags, 3 thumbnail concepts (composition, text overlay, palette, emotion trigger, image prompt), a pinned comment, an end-screen plan |

## How it works
- **The crew** (`yt_agents/crew.py`): `StudioCrew` holds the members, runs them together (`work_together`), or gives work to one or more of them (`assign`, `assign_many`). `yt_agents/orchestrator.py` runs the steps over shared state.
- **Typed contracts:** every hand-off is a Pydantic model (`yt_agents/schemas.py`). The same models become the JSON Schema for the model's structured output.
- **Checked twice:** Pydantic checks the rules a JSON Schema can't express (title length, hook ≤ 30s, pattern-interrupt spacing, EDL ↔ B-roll references, YouTube's tag and description limits). If a check fails, the agent sends the errors back and asks for a fix (`YT_AGENT_REPAIRS`, default 2).
- **State and resume:** after every step, `outputs/<run_id>/state.json` is saved. A failed run picks up where it stopped with `--resume`.
- **AI providers** (`yt_agents/llm.py`):
  - **Claude** (default when `ANTHROPIC_API_KEY` is set): `claude-opus-5-5`, adaptive thinking, `effort=high`, streaming, server-side refusal fallbacks (`YT_AGENT_FALLBACKS=0` turns them off).
  - **Google Gemini free tier** (used when only `GEMINI_API_KEY` is set, or with `--provider gemini`): `gemini-2.5-flash` by default, change with `GEMINI_MODEL` or `--model`. Free-tier prompts may be used by Google to improve its products.
  - **Mock** (`--mock`): offline, deterministic, no API calls.
- **YouTube Data API v3** (`integrations/youtube_api.py`): if `YOUTUBE_API_KEY` is set, Quill gets the top competitor videos and tags in its brief. Every run also writes the `videos.insert` request body.

## Keep your API keys private

Your API keys (Claude, Gemini, YouTube) work like passwords. Anyone who has one can use your account and your quota, and with a paid key they can run up your bill.

- **Never share a key.** Don't paste it into chat (including AI chats), email, Discord, screenshots, videos or issues.
- **Never put a key in the code.** Keys go only in your local `.env` file. The code reads them from there.
- **Never commit `.env`.** It is already listed in `.gitignore`, so git skips it. Don't remove that line, and don't use `git add -f .env`.
- **Only `.env.example` goes in git**, and it must hold placeholders only, never real keys.
- **Check before you push.** Run `python scripts/check_secrets.py`. It fails if it finds anything that looks like a real key in the files git would commit. The test suite runs it too.
- **If a key leaks, revoke it right away** and create a new one:
  - Claude: https://console.anthropic.com/settings/keys
  - Gemini: https://aistudio.google.com/app/apikey
  - YouTube: https://console.cloud.google.com/apis/credentials

  Deleting the commit is not enough, because the key stays in git history and copies.
- **In Claude cloud sessions,** save keys through the secure form or the environment settings, not in chat.

## Setup
```bash
pip install -r requirements.txt
cp .env.example .env   # put your keys in .env only; it is never committed
```
Free Gemini key: https://aistudio.google.com/app/apikey

## Run the crew together
```bash
python youtube_orchestrator.py "how compound interest actually works"
python youtube_orchestrator.py "sourdough for beginners" --length 12 --audience "home bakers" --channel "Crumb Lab"
python youtube_orchestrator.py "sourdough for beginners" --provider gemini
python youtube_orchestrator.py --brief-file brief.json
python youtube_orchestrator.py "anything" --mock
python youtube_orchestrator.py --resume <run_id> --from-step beacon
python -m pytest -q
```

## Run members separately
```bash
python youtube_orchestrator.py --crew                                   # list the crew
python youtube_orchestrator.py --agent quill "sourdough for beginners"  # script only
python youtube_orchestrator.py --agent reel --run-id <run_id>           # edit plan for that run's script
python youtube_orchestrator.py --agent reel --script my_script.json     # ...or for a script file
python youtube_orchestrator.py --agent beacon --run-id <run_id>         # packaging only
python youtube_orchestrator.py --agent quill,beacon "topic"             # any subset
```
Each solo job is saved as a run, so another member can pick it up later with `--run-id`. Beacon only needs a script; it uses Reel's edit plan when one exists. `--agent` also accepts role words (`script`, `editor`, `seo`).

Output in `outputs/<run_id>/`: `01_script.json`, `02_editing.json`, `03_seo.json`, `edl.csv` (SMPTE timecodes for an NLE), `production_pack.md`, `youtube_upload_body.json`, `state.json`.

## Using it from Python
```python
from yt_agents import Settings, StudioCrew, VideoBrief, make_backend

settings = Settings()
crew = StudioCrew(make_backend(settings), settings)

result = crew.work_together(VideoBrief(topic="..."))        # all three

draft = crew.assign("quill", brief=VideoBrief(topic="..."))  # solo jobs
crew.assign("reel", run_id=draft.run_id)
crew.assign("beacon", run_id=draft.run_id)
```

## Uploading
The upload body is ready for `googleapiclient`. Uploading needs OAuth with the `youtube.upload` scope:
```python
youtube.videos().insert(part="snippet,status", body=body, media_body=MediaFileUpload("final.mp4")).execute()
```
