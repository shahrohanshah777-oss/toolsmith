"""Measure the real Planner prompt size: system prompt + app context + the 14 tool schemas.

Every agent request carries this prefix, so it sets the API token budget (docs/compute_plan.md §3).
Counts use the base model's tokenizer and chat template; Groq models tokenize differently, so their
counts are measured from API usage in Phase 3.

    python -m toolsmith.eval.prompt_size --out results/phase1/prompt_size.json

Needs the `hf` extra (tokenizer files only, no weights).
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from statistics import mean
from typing import Any

from toolsmith.sim.context import build_context
from toolsmith.sim.sample import sample_state
from toolsmith.spec import load_tools, render_system_prompt


def measure(model: str, seeds: list[int]) -> dict[str, Any]:
    from transformers import AutoTokenizer

    tok = AutoTokenizer.from_pretrained(model)

    def n(text: str) -> int:
        return len(tok(text, add_special_tokens=False)["input_ids"])

    def render(messages: list[dict[str, str]], tools: list[dict[str, Any]] | None) -> str:
        out: str = tok.apply_chat_template(
            messages, tools=tools, add_generation_prompt=True, tokenize=False,
            enable_thinking=False,
        )  # fmt: skip
        return out

    rows = []
    for seed in seeds:
        ctx = build_context(sample_state(seed))
        system = render_system_prompt(ctx)
        msgs = [{"role": "system", "content": system}, {"role": "user", "content": "hi"}]
        bare = [{"role": "system", "content": "x"}, {"role": "user", "content": "hi"}]
        full = n(render(msgs, load_tools()))
        rows.append(
            {
                "seed": seed,
                "visible_items": len(ctx.visible_items),
                "prompt_tokens": full,
                "tool_schema_tokens": n(render(bare, load_tools())) - n(render(bare, None)),
                "system_prompt_tokens": n(system),
            }
        )
    return {
        "model": model,
        "n_tools": len(load_tools()),
        "seeds": seeds,
        "mean_prompt_tokens": round(mean(r["prompt_tokens"] for r in rows), 1),
        "max_prompt_tokens": max(r["prompt_tokens"] for r in rows),
        "tool_schema_tokens": rows[0]["tool_schema_tokens"],
        "rows": rows,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--model", default="Qwen/Qwen3.5-2B")
    parser.add_argument("--seeds", type=int, nargs="+", default=list(range(10)))
    parser.add_argument("--out", type=Path, default=Path("results/phase1/prompt_size.json"))
    args = parser.parse_args()
    result = measure(args.model, args.seeds)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(result, indent=2) + "\n", encoding="utf-8")
    print({k: v for k, v in result.items() if k != "rows"})


if __name__ == "__main__":
    main()
