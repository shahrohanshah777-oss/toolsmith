"""Load the benchmark contract from `spec/`: tool schemas and the system prompt template.

Inside a built wheel the spec ships as `toolsmith/_spec` (see pyproject `force-include`); in the
repo it is read from `spec/` at the root. Both hold the same files.
"""

from __future__ import annotations

import json
from functools import cache
from pathlib import Path
from typing import Any

from toolsmith.sim.context import AppContext, render_context

_BEGIN = "<!-- BEGIN PROMPT -->"
_END = "<!-- END PROMPT -->"


def spec_dir() -> Path:
    packaged = Path(__file__).parent / "_spec"
    if packaged.is_dir():
        return packaged
    return Path(__file__).resolve().parents[1] / "spec"


@cache
def load_tools() -> list[dict[str, Any]]:
    tools: list[dict[str, Any]] = json.loads(
        (spec_dir() / "tools.json").read_text(encoding="utf-8")
    )
    return tools


@cache
def prompt_template() -> str:
    text = (spec_dir() / "system_prompt.md").read_text(encoding="utf-8")
    start, end = text.index(_BEGIN) + len(_BEGIN), text.index(_END)
    return text[start:end].strip()


def render_system_prompt(context: AppContext) -> str:
    return prompt_template().replace("{app_context}", render_context(context))
