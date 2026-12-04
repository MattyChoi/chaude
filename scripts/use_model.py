#!/usr/bin/env -S uv run --script
# /// script
# requires-python = ">=3.12"
# dependencies = []
# ///
"""
Switch the model llama-server runs by applying a preset from presets/ to .env.

    uv run scripts/use_model.py                 # list presets, mark the active one
    uv run scripts/use_model.py qwen3.6-27b     # apply a preset (backs up .env to .env.bak)
    make models / make use-model MODEL=qwen4-35b-a3b

A preset is a plain KEY=VALUE file. Applying it replaces the block between the
">>> MODEL PRESET" / "<<< MODEL PRESET" markers in .env. Older .env files without
markers are migrated: matching keys are removed and a marked block is inserted
where the first of them was. Everything else in .env is left untouched.
"""

from __future__ import annotations

import shutil
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
PRESETS = ROOT / "presets"
ENV = ROOT / ".env"
EXAMPLE = ROOT / ".env.example"
BEGIN, END = "# >>> MODEL PRESET", "# <<< MODEL PRESET"


def parse(lines: list[str]) -> dict[str, str]:
    out = {}
    for line in lines:
        s = line.strip()
        if s and not s.startswith("#") and "=" in s:
            k, v = s.split("=", 1)
            out[k.strip()] = v.strip()
    return out


def presets() -> dict[str, Path]:
    return {p.stem: p for p in sorted(PRESETS.glob("*.env"))}


def describe(p: Path) -> str:
    first = next((ln for ln in p.read_text().splitlines() if ln.startswith("#")), "# ")
    return first.lstrip("# ").strip()


def list_presets() -> None:
    active = parse(ENV.read_text().splitlines()).get("MODEL_ALIAS") if ENV.exists() else None
    print("Model presets (presets/*.env):")
    for name, p in presets().items():
        mark = "*" if parse(p.read_text().splitlines()).get("MODEL_ALIAS") == active else " "
        print(f" {mark} {name:<18} {describe(p)}")
    print("\nSwitch with:  make use-model MODEL=<name>")


def apply(name: str) -> None:
    available = presets()
    if name not in available:
        sys.exit(f"unknown preset '{name}'. Available: {', '.join(available)}")
    preset_lines = [
        ln
        for ln in available[name].read_text().splitlines()
        if ln.strip() and not ln.startswith("#")
    ]
    keys = set(parse(preset_lines))
    block = [f"{BEGIN}: {name}", *preset_lines, END]

    if not ENV.exists():
        shutil.copy(EXAMPLE, ENV)
        print("created .env from .env.example")
    shutil.copy(ENV, ROOT / ".env.bak")
    lines = ENV.read_text().splitlines()

    begin = next((i for i, ln in enumerate(lines) if ln.startswith(BEGIN)), None)
    end = next((i for i, ln in enumerate(lines) if ln.startswith(END)), None)
    if begin is not None and end is not None and end > begin:
        lines[begin : end + 1] = block
    else:  # migrate an older .env without markers
        positions = [
            i for i, ln in enumerate(lines) if ln.split("=", 1)[0].strip() in keys and "=" in ln
        ]
        insert_at = positions[0] if positions else len(lines)
        lines = [ln for i, ln in enumerate(lines) if i not in set(positions)]
        lines[insert_at:insert_at] = block

    ENV.write_text("\n".join(lines) + "\n")
    p = parse(preset_lines)
    print(f"Active model preset: {name}  ({p.get('HF_MODEL')}, alias {p.get('MODEL_ALIAS')})")
    print("Previous .env saved as .env.bak. Apply with:")
    print("  docker compose pull llama-server && docker compose up -d llama-server && make logs")


if __name__ == "__main__":
    list_presets() if len(sys.argv) < 2 else apply(sys.argv[1])
