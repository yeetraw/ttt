"""Timing helpers shared across agents."""

from __future__ import annotations

import re


def fmt_ts(seconds: float) -> str:
    """Seconds -> YouTube chapter timestamp ('MM:SS' or 'H:MM:SS')."""
    total = int(round(max(seconds, 0)))
    h, rem = divmod(total, 3600)
    m, s = divmod(rem, 60)
    return f"{h}:{m:02d}:{s:02d}" if h else f"{m:02d}:{s:02d}"


def fmt_tc(seconds: float, fps: int = 30) -> str:
    """Seconds -> SMPTE-style timecode 'HH:MM:SS:FF' for NLE EDLs."""
    frames_total = int(round(max(seconds, 0) * fps))
    s_total, ff = divmod(frames_total, fps)
    h, rem = divmod(s_total, 3600)
    m, s = divmod(rem, 60)
    return f"{h:02d}:{m:02d}:{s:02d}:{ff:02d}"


def word_count(text: str) -> int:
    return len(re.findall(r"\b[\w'’-]+\b", text))


def spoken_seconds(text: str, wpm: int = 155) -> float:
    return word_count(text) / wpm * 60
