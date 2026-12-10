#!/usr/bin/env python3
"""Fail if a real-looking API key is in the files git would commit.

Usage:  python scripts/check_secrets.py
Checks every tracked file plus every new file git would add (not ignored ones).
"""

from __future__ import annotations

import re
import subprocess
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent

PATTERNS = {
    "Anthropic API key": re.compile(r"sk-ant-[A-Za-z0-9_\-]{20,}"),
    "Google / Gemini / YouTube API key": re.compile(r"AIza[0-9A-Za-z_\-]{35}"),
    "OpenAI-style key": re.compile(r"\bsk-(?:proj-)?[A-Za-z0-9]{32,}"),
    "GitHub token": re.compile(r"\bgh[pousr]_[A-Za-z0-9]{36,}"),
    "Key assigned in .env style": re.compile(
        r"^\s*(?:ANTHROPIC_API_KEY|GEMINI_API_KEY|GOOGLE_API_KEY|YOUTUBE_API_KEY)\s*=\s*(?!sk-ant-\.\.\.)(\S{16,})",
        re.MULTILINE,
    ),
}
SKIP_SUFFIXES = {".zip", ".png", ".jpg", ".jpeg", ".gif", ".mp4", ".pdf"}


def files_to_check() -> list[Path]:
    try:
        out = subprocess.run(
            ["git", "ls-files", "--cached", "--others", "--exclude-standard"],
            cwd=ROOT, capture_output=True, text=True, check=True,
        ).stdout
        return [ROOT / f for f in out.splitlines() if f]
    except (subprocess.CalledProcessError, FileNotFoundError):
        return [p for p in ROOT.rglob("*") if p.is_file() and ".git" not in p.parts]


def scan() -> list[str]:
    problems: list[str] = []
    if (ROOT / ".env").exists():
        ignored = subprocess.run(["git", "check-ignore", "-q", ".env"], cwd=ROOT).returncode == 0
        if not ignored:
            problems.append(".env exists but is NOT ignored by git; add '.env' to .gitignore")
    for path in files_to_check():
        if path.suffix.lower() in SKIP_SUFFIXES or path.name == ".env" or not path.is_file():
            continue
        try:
            text = path.read_text(encoding="utf-8")
        except (UnicodeDecodeError, OSError):
            continue
        for label, rx in PATTERNS.items():
            for m in rx.finditer(text):
                line = text.count("\n", 0, m.start()) + 1
                problems.append(f"{path.relative_to(ROOT)}:{line}: looks like a {label}")
    return problems


def main() -> int:
    problems = scan()
    if problems:
        print("Possible secrets found. Do NOT commit or share these:")
        for p in problems:
            print("  -", p)
        print("Move keys into .env (which git ignores). If a key was already shared, revoke it.")
        return 1
    print("No API keys found in files git would commit.")
    return 0


if __name__ == "__main__":
    sys.exit(main())
