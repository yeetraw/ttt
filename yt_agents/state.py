"""Pipeline state: persisted after every step so runs can resume."""

from __future__ import annotations

import json
import uuid
from datetime import datetime, timezone
from enum import Enum
from pathlib import Path

from pydantic import BaseModel, Field

from .schemas import EditingOutput, ScriptOutput, SEOOutput, VideoBrief


class Step(str, Enum):
    SCRIPT = "script"
    EDITING = "editing"
    SEO = "seo"


STEP_ORDER = [Step.SCRIPT, Step.EDITING, Step.SEO]


class StepRecord(BaseModel):
    status: str = "pending"  # pending | running | done | failed | provided
    started_at: str | None = None
    finished_at: str | None = None
    warnings: list[str] = Field(default_factory=list)
    error: str | None = None


class PipelineState(BaseModel):
    run_id: str
    created_at: str
    brief: VideoBrief
    script: ScriptOutput | None = None
    editing: EditingOutput | None = None
    seo: SEOOutput | None = None
    steps: dict[Step, StepRecord] = Field(default_factory=lambda: {s: StepRecord() for s in STEP_ORDER})

    @classmethod
    def new(cls, brief: VideoBrief) -> "PipelineState":
        now = datetime.now(timezone.utc)
        slug = "".join(c if c.isalnum() else "-" for c in brief.topic.lower())[:40].strip("-")
        return cls(
            run_id=f"{now:%Y%m%d-%H%M%S}-{slug}-{uuid.uuid4().hex[:6]}",
            created_at=now.isoformat(),
            brief=brief,
        )

    # ---- persistence --------------------------------------------------- #
    def run_dir(self, root: Path) -> Path:
        d = root / self.run_id
        d.mkdir(parents=True, exist_ok=True)
        return d

    def save(self, root: Path) -> Path:
        path = self.run_dir(root) / "state.json"
        tmp = path.with_suffix(".tmp")
        tmp.write_text(self.model_dump_json(indent=2), encoding="utf-8")
        tmp.replace(path)  # atomic
        return path

    @classmethod
    def load(cls, root: Path, run_id: str) -> "PipelineState":
        return cls.model_validate_json((root / run_id / "state.json").read_text(encoding="utf-8"))

    def write_artifact(self, root: Path, name: str, model: BaseModel) -> Path:
        path = self.run_dir(root) / name
        path.write_text(json.dumps(model.model_dump(mode="json"), indent=2, ensure_ascii=False), encoding="utf-8")
        return path

    # ---- step bookkeeping --------------------------------------------- #
    def mark(self, step: Step, status: str, *, warnings: list[str] | None = None, error: str | None = None) -> None:
        rec = self.steps[step]
        now = datetime.now(timezone.utc).isoformat()
        if status == "running":
            rec.started_at, rec.error = now, None
        if status in {"done", "failed"}:
            rec.finished_at = now
        rec.status = status
        if warnings is not None:
            rec.warnings = warnings
        if error is not None:
            rec.error = error
