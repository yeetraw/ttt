from __future__ import annotations

import json
from dataclasses import replace
from types import SimpleNamespace

import anthropic
import pytest
from pydantic import ValidationError

from integrations.timing import fmt_tc, fmt_ts
from youtube_orchestrator import YouTubeOrchestrator, main
from yt_agents import (
    ROSTER,
    AgentFailure,
    ClaudeBackend,
    GeminiBackend,
    LLMError,
    MockBackend,
    PipelineState,
    ScriptOutput,
    ScriptStrategyAgent,
    SEOOutput,
    Settings,
    Step,
    StudioCrew,
    VideoBrief,
    make_backend,
    resolve,
)
from yt_agents.llm import _GeminiHTTPError
from yt_agents.mock_data import BUILDERS
from yt_agents.schemas import EditingOutput, TitleVariant


@pytest.fixture
def settings(tmp_path):
    return replace(Settings(), output_dir=tmp_path, youtube_api_key=None, max_repair_attempts=1)


@pytest.fixture
def brief():
    return VideoBrief(topic="compound interest", target_length_minutes=6)


# ---------------------------------------------------------------- schemas ---


def test_title_over_50_chars_rejected():
    with pytest.raises(ValidationError):
        TitleVariant(title="x" * 51, ctr_angle="curiosity", predicted_ctr_rank=1)


def test_hook_must_end_by_30s(brief):
    data = BUILDERS["ScriptOutput"]({"brief": brief})
    data["segments"][0]["end_sec"] = 35
    data["segments"][1]["start_sec"] = 35
    with pytest.raises(ValidationError, match="hook must start at 0s and end by 30s"):
        ScriptOutput.model_validate(data)


def test_pattern_interrupt_cadence_enforced(brief):
    data = BUILDERS["ScriptOutput"]({"brief": brief})
    for s in data["segments"]:
        if s["type"] == "pattern_interrupt":
            s["type"] = "body"
    with pytest.raises(ValidationError, match="pattern interrupt"):
        ScriptOutput.model_validate(data)


def test_editing_rejects_unknown_broll_asset(brief):
    script = ScriptOutput.model_validate(BUILDERS["ScriptOutput"]({"brief": brief}))
    data = BUILDERS["EditingOutput"]({"script": script})
    data["edl"][1]["source"] = "broll_999"
    with pytest.raises(ValidationError, match="unknown asset_ids"):
        EditingOutput.model_validate(data)


def test_timestamps():
    assert fmt_ts(0) == "00:00"
    assert fmt_ts(125) == "02:05"
    assert fmt_ts(3725) == "1:02:05"
    assert fmt_tc(1.5, fps=30) == "00:00:01:15"


# --------------------------------------------------------------- pipeline ---


def test_full_mock_pipeline(settings, brief):
    result = YouTubeOrchestrator(MockBackend(), settings).run(brief)
    assert result.script and result.editing and result.seo
    assert all(len(t.title) <= 50 for t in result.seo.title_variants)
    run_dir = settings.output_dir / result.run_id
    for name in ["01_script.json", "02_editing.json", "03_seo.json", "edl.csv",
                 "production_pack.md", "youtube_upload_body.json", "state.json"]:
        assert (run_dir / name).exists(), name
    state = PipelineState.load(settings.output_dir, result.run_id)
    assert all(r.status == "done" for r in state.steps.values())
    body = json.loads((run_dir / "youtube_upload_body.json").read_text())
    assert body["snippet"]["title"] == result.seo.title_variants[result.seo.recommended_title_index].title
    assert "00:00" in result.seo.description


class FlakyBackend(MockBackend):
    """Returns an invalid script first, then a valid one."""

    def __init__(self):
        self.calls, self.prompts = 0, []

    def generate(self, *, system, prompt, output_model, context):
        self.calls += 1
        self.prompts.append(prompt)
        text = super().generate(system=system, prompt=prompt, output_model=output_model, context=context)
        if self.calls == 1:
            data = json.loads(text)
            data["hook_variants"] = data["hook_variants"][:1]
            return json.dumps(data)
        return text


def test_repair_loop_recovers(settings, brief):
    backend = FlakyBackend()
    out = ScriptStrategyAgent(backend, settings).run(brief)
    assert isinstance(out, ScriptOutput)
    assert backend.calls == 2
    assert "<validation_errors>" in backend.prompts[1] and "hook_variants" in backend.prompts[1]


class AlwaysBad(MockBackend):
    def generate(self, **kw):
        return "{}"


def test_failure_is_persisted_and_resumable(settings, brief):
    orch = YouTubeOrchestrator(AlwaysBad(), settings)
    with pytest.raises(AgentFailure):
        orch.run(brief)
    run_id = orch.current_run_id
    state = PipelineState.load(settings.output_dir, run_id)
    assert state.steps[Step.SCRIPT].status == "failed"
    assert (settings.output_dir / run_id / "script_last_invalid_output.json").exists()

    result = YouTubeOrchestrator(MockBackend(), settings).run(state=state)
    assert result.seo is not None
    assert result.run_id == run_id


def test_from_step_only_reruns_later_steps(settings, brief):
    first = YouTubeOrchestrator(MockBackend(), settings).run(brief)
    state = PipelineState.load(settings.output_dir, first.run_id)

    class CountingBackend(MockBackend):
        def __init__(self):
            self.seen = []

        def generate(self, **kw):
            self.seen.append(kw["output_model"].__name__)
            return super().generate(**kw)

    b = CountingBackend()
    YouTubeOrchestrator(b, settings).run(state=state, from_step=Step.SEO)
    assert b.seen == ["SEOOutput"]


def test_cli_mock(tmp_path, capsys):
    rc = main(["budget travel in japan", "--mock", "--length", "5", "--output-dir", str(tmp_path)])
    assert rc == 0
    assert "Done:" in capsys.readouterr().out


# ---------------------------------------------------------- Claude backend ---


class FakeStream:
    def __init__(self, message):
        self.message = message

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False

    def get_final_message(self):
        return self.message


def _fake_client(message, captured):
    def stream(**kwargs):
        captured.update(kwargs)
        return FakeStream(message)

    return SimpleNamespace(beta=SimpleNamespace(messages=SimpleNamespace(stream=stream)))


def _msg(text, stop_reason="end_turn"):
    return SimpleNamespace(
        content=[SimpleNamespace(type="thinking", thinking=""), SimpleNamespace(type="text", text=text)],
        stop_reason=stop_reason,
        stop_details=SimpleNamespace(category="cyber") if stop_reason == "refusal" else None,
        usage=SimpleNamespace(input_tokens=1, output_tokens=1),
        model="claude-opus-5-5",
    )


@pytest.mark.parametrize("model", [ScriptOutput, EditingOutput, SEOOutput])
def test_claude_request_shape(settings, model):
    captured: dict = {}
    backend = ClaudeBackend(settings, client=_fake_client(_msg('{"ok": true}'), captured))
    text = backend.generate(system="sys", prompt="hi", output_model=model, context={})
    assert text == '{"ok": true}'
    assert captured["model"] == settings.model
    assert captured["thinking"] == {"type": "adaptive"}
    fmt = captured["output_config"]["format"]
    assert fmt["type"] == "json_schema" and fmt["schema"]["additionalProperties"] is False
    assert captured["fallbacks"] == "default"
    assert captured["betas"] == [ClaudeBackend.FALLBACK_BETA]
    json.dumps(fmt["schema"])  # must be JSON-serialisable for the API


def test_claude_refusal_raises(settings):
    backend = ClaudeBackend(settings, client=_fake_client(_msg("", "refusal"), {}))
    with pytest.raises(LLMError, match="declined"):
        backend.generate(system="s", prompt="p", output_model=ScriptOutput, context={})


def test_claude_max_tokens_raises(settings):
    backend = ClaudeBackend(settings, client=_fake_client(_msg("{", "max_tokens"), {}))
    with pytest.raises(LLMError, match="max_tokens"):
        backend.generate(system="s", prompt="p", output_model=ScriptOutput, context={})


def test_anthropic_sdk_available():
    assert hasattr(anthropic, "transform_schema")


# ------------------------------------------------------------------- crew ---


def test_crew_has_named_members():
    assert [m.name for m in ROSTER.values()] == ["Quill", "Reel", "Beacon"]
    assert resolve("seo").name == "Beacon"
    assert resolve("Editor").name == "Reel"
    with pytest.raises(KeyError):
        resolve("bob")


def test_crew_together(settings, brief):
    result = StudioCrew(MockBackend(), settings).work_together(brief)
    assert result.script and result.editing and result.seo


def test_solo_jobs_chain_through_run_id(settings, brief):
    crew = StudioCrew(MockBackend(), settings)
    r1 = crew.assign("quill", brief=brief)
    assert r1.script and not r1.editing and not r1.seo
    r2 = crew.assign("reel", run_id=r1.run_id)
    assert r2.run_id == r1.run_id and r2.editing and not r2.seo
    r3 = crew.assign("beacon", run_id=r1.run_id)
    assert r3.seo and r3.editing


def test_beacon_works_without_reel(settings, brief):
    crew = StudioCrew(MockBackend(), settings)
    script = crew.assign("quill", brief=brief).script
    result = crew.assign("beacon", script=script)
    assert result.seo and result.editing is None
    state = PipelineState.load(settings.output_dir, result.run_id)
    assert state.steps[Step.SCRIPT].status == "provided"


def test_reel_without_script_fails_clearly(settings):
    with pytest.raises(AgentFailure, match="Reel needs a script"):
        StudioCrew(MockBackend(), settings).assign("reel")


def test_subset_runs_in_pipeline_order(settings, brief):
    result = StudioCrew(MockBackend(), settings).assign_many(["beacon", "quill"], brief=brief)
    assert result.script and result.seo and result.editing is None


def test_cli_solo_and_bad_name(tmp_path, capsys):
    assert main(["--mock", "--output-dir", str(tmp_path), "--agent", "quill", "a topic"]) == 0
    assert main(["--mock", "--output-dir", str(tmp_path), "--agent", "bob", "x"]) == 2
    assert main(["--crew"]) == 0
    assert "Quill" in capsys.readouterr().out


# ----------------------------------------------------------------- gemini ---


def _gemini_reply(text, finish="stop"):
    return {"choices": [{"message": {"content": text}, "finish_reason": finish}]}


def test_gemini_request_shape_and_agent_run(settings, brief):
    sent = []
    replies = [json.dumps(BUILDERS["ScriptOutput"]({"brief": brief}))]

    def transport(url, body):
        sent.append((url, body))
        return _gemini_reply(replies.pop(0))

    g = GeminiBackend(replace(settings, gemini_model="gemini-x"), api_key="k", transport=transport)
    out = ScriptStrategyAgent(g, settings).run(brief)
    assert out.segments
    url, body = sent[0]
    assert url.endswith("/openai/chat/completions")
    assert body["model"] == "gemini-x"
    fmt = body["response_format"]
    assert fmt["type"] == "json_schema"
    assert "$ref" not in json.dumps(fmt["json_schema"]["schema"])


def test_gemini_schema_fallback_and_errors(settings):
    calls = []

    def transport(url, body):
        calls.append(body)
        if len(calls) == 1:
            raise _GeminiHTTPError(400, "Invalid JSON schema field")
        return _gemini_reply('{"a": 1}')

    g = GeminiBackend(settings, api_key="k", transport=transport)
    assert g.generate(system="s", prompt="p", output_model=ScriptOutput, context={}) == '{"a": 1}'
    assert calls[1]["response_format"] == {"type": "json_object"}
    assert "JSON Schema" in calls[1]["messages"][1]["content"]

    def bad_key(url, body):
        raise _GeminiHTTPError(403, "API key not valid")

    with pytest.raises(LLMError, match="API key"):
        GeminiBackend(settings, api_key="k", transport=bad_key).generate(
            system="s", prompt="p", output_model=ScriptOutput, context={})

    def truncated(url, body):
        return _gemini_reply("{", "length")

    with pytest.raises(LLMError, match="token limit"):
        GeminiBackend(settings, api_key="k", transport=truncated).generate(
            system="s", prompt="p", output_model=ScriptOutput, context={})


def test_provider_selection(settings, monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("GOOGLE_API_KEY", raising=False)
    with pytest.raises(LLMError, match="GEMINI_API_KEY"):
        make_backend(replace(settings, provider="gemini"))
    monkeypatch.setenv("GEMINI_API_KEY", "x")
    assert isinstance(make_backend(replace(settings, provider="gemini")), GeminiBackend)
    assert isinstance(make_backend(replace(settings, provider="mock")), MockBackend)


# ---------------------------------------------------------------- secrets ---

import importlib.util  # noqa: E402
import subprocess  # noqa: E402
from pathlib import Path  # noqa: E402

_ROOT = Path(__file__).resolve().parent.parent


def _load_checker():
    spec = importlib.util.spec_from_file_location("check_secrets", _ROOT / "scripts" / "check_secrets.py")
    mod = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(mod)
    return mod


def test_no_api_keys_in_repo():
    assert _load_checker().scan() == []


def test_env_file_is_git_ignored():
    assert ".env" in (_ROOT / ".gitignore").read_text().splitlines()


def test_checker_detects_keys():
    mod = _load_checker()
    fake = "sk-ant-" + "a" * 30
    assert mod.PATTERNS["Anthropic API key"].search(fake)
    assert mod.PATTERNS["Google / Gemini / YouTube API key"].search("AIza" + "B" * 35)
    assert mod.PATTERNS["Key assigned in .env style"].search("GEMINI_API_KEY=" + "x" * 20)
    assert not mod.PATTERNS["Key assigned in .env style"].search("ANTHROPIC_API_KEY=sk-ant-...")
