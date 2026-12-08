"""Render each candidate model's native chat template with tools (CPU, tokenizer files only).

Verifies the native tool-call format and measures how many prompt tokens the system prompt and tool
schemas cost, which drives the API token budget in docs/compute_plan.md.

    python -m toolsmith.probe.chat_templates --out results/phase0/chat_templates

Needs the `hf` extra (transformers). Downloads only tokenizer and template files, not weights.
"""

from __future__ import annotations

import argparse
import json
import random
from pathlib import Path
from typing import Any

from toolsmith.probe.fixtures import TOOLS, make_conversation

DEFAULT_MODELS = ("Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-0.8B", "Qwen/Qwen3-1.7B")


def render(model: str, seed: int = 0) -> dict[str, Any]:
    """Render one 1-round conversation and return the text plus token counts."""
    from transformers import AutoTokenizer  # lazy: keeps `import toolsmith` light

    tok = AutoTokenizer.from_pretrained(model)
    messages = make_conversation(random.Random(seed), rounds=1)
    # enable_thinking=False is the setting every model will be evaluated with (non-thinking mode).
    kwargs = {"tools": TOOLS, "tokenize": False, "enable_thinking": False}
    full: str = tok.apply_chat_template(messages, **kwargs)
    prompt: str = tok.apply_chat_template(messages[:2], add_generation_prompt=True, **kwargs)
    no_tools: str = tok.apply_chat_template(
        messages[:2], add_generation_prompt=True, tokenize=False, enable_thinking=False
    )

    def n(text: str) -> int:
        return len(tok(text, add_special_tokens=False)["input_ids"])

    return {
        "model": model,
        "n_tools": len(TOOLS),
        "prompt_tokens_with_tools": n(prompt),
        "prompt_tokens_without_tools": n(no_tools),
        "tool_schema_tokens": n(prompt) - n(no_tools),
        "full_conversation_tokens": n(full),
        "rendered": full,
    }


def main(argv: list[str] | None = None) -> None:
    parser = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    parser.add_argument("--models", nargs="+", default=list(DEFAULT_MODELS))
    parser.add_argument("--out", type=Path, default=Path("results/phase0/chat_templates"))
    args = parser.parse_args(argv)

    args.out.mkdir(parents=True, exist_ok=True)
    summary = []
    for model in args.models:
        result = render(model)
        slug = model.replace("/", "__")
        (args.out / f"{slug}.txt").write_text(result.pop("rendered"), encoding="utf-8")
        summary.append(result)
        print(json.dumps(result))
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
