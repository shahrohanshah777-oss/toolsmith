"""Smoke test: SFT rows match inference rendering, and a run trains, stops and resumes on CPU.

Skipped unless the ML CPU stack is installed; needs network access for the Qwen3.5 tokenizer and
config at the pinned revision.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest
import yaml

pytestmark = pytest.mark.smoke

for _mod in ("torch", "transformers", "trl", "peft", "datasets"):
    pytest.importorskip(_mod)

from toolsmith.data.sft import SFTExample  # noqa: E402
from toolsmith.train import sft  # noqa: E402
from toolsmith.train.rows import IGNORE, build_rows, planner_rows  # noqa: E402

ROOT = Path(__file__).resolve().parents[1]
CONFIG = ROOT / "configs" / "train" / "sft_main.yaml"


@pytest.fixture(scope="module")
def tokenizer() -> object:
    return sft.load_tokenizer(sft.load_config(CONFIG))


def test_rows_train_only_the_chosen_turns_as_rendered_at_inference(tokenizer: object) -> None:
    lines = (ROOT / "data/train/sft_dedup.jsonl").read_text(encoding="utf-8").splitlines()
    exs = [SFTExample.model_validate_json(ln) for ln in lines[:60]]
    for ex in exs:
        rows = planner_rows(ex, tokenizer)  # raises RowError on any mismatch
        trained = sum(r.trained_tokens for r in rows)
        assert trained > 0
        # One row per user message that has a trained turn after it.
        assert len(rows) <= sum(1 for m in ex.messages if m.role == "user")
        for r in rows:
            assert len(r.input_ids) == len(r.labels)
            assert r.labels[-1] == IGNORE or tokenizer.decode([r.labels[-1]]) == "<|im_end|>"  # type: ignore[attr-defined]


def test_an_xlam_style_row_has_loss_on_the_calls_only(tokenizer: object) -> None:
    tools = [{"type": "function", "function": {"name": "weather", "description": "Weather.",
              "parameters": {"type": "object", "properties": {"city": {"type": "string"}},
                             "required": ["city"]}}}]  # fmt: skip
    msgs = [{"role": "user", "content": "Weather in Oslo?"},
            {"role": "assistant", "content": "", "tool_calls": [{"id": "c1", "type": "function",
             "function": {"name": "weather", "arguments": '{"city": "Oslo"}'}}]}]  # fmt: skip
    (row,) = build_rows("x", msgs, [1], tools, tokenizer)
    text = tokenizer.decode([t for t in row.labels if t != IGNORE])  # type: ignore[attr-defined]
    assert text.startswith("<tool_call>") and "Oslo" in text and text.endswith("<|im_end|>")


def _losses(runs: Path, run_id: str) -> dict[int, float]:
    lines = (runs / run_id / "log_history.jsonl").read_text().splitlines()
    return {h["step"]: h["loss"] for h in map(json.loads, lines) if "loss" in h}


def test_a_stopped_run_resumes_to_the_same_loss(tmp_path: Path) -> None:
    cfg = yaml.safe_load(CONFIG.read_text())
    cfg["smoke"] = {"planner_examples": 2, "xlam_examples": 1, "max_steps": 2}
    # A tiny invented xLAM-style file exercises the mix-in path (the real sample is not in git).
    xlam = tmp_path / "xlam.jsonl"
    record = {"id": "xlam-0", "tools": [{"type": "function", "function": {
        "name": "weather", "description": "Weather.", "parameters": {"type": "object",
        "properties": {"city": {"type": "string"}}, "required": ["city"]}}}],
        "messages": [{"role": "user", "content": "Weather in Oslo?"},
                     {"role": "assistant", "content": "", "tool_calls": [{"id": "c1",
                      "type": "function", "function": {"name": "weather",
                      "arguments": '{"city": "Oslo"}'}}]}]}  # fmt: skip
    xlam.write_text(json.dumps(record) + "\n")
    cfg["data"] |= {"xlam": str(xlam), "xlam_share": 0.2}
    config = tmp_path / "cfg.yaml"
    config.write_text(yaml.safe_dump(cfg))
    runs = tmp_path / "runs"

    def run(name: str, *extra: str) -> dict[str, object]:
        argv = ["--config", str(config), "--smoke", "--work-dir", str(tmp_path / name),
                "--runs-dir", str(runs / name), *extra]  # fmt: skip
        assert sft.main(argv) == 0
        out: dict[str, object] = json.loads((runs / name / "sft-main-smoke/run.json").read_text())
        return out

    whole = run("whole")
    assert whole["finished"] and whole["global_step"] == 2
    assert whole["data"]["xlam_examples"] == 1  # type: ignore[index]

    first = run("split", "--session-steps", "1")
    assert not first["finished"] and first["global_step"] == 1
    second = run("split")
    assert second["finished"] and second["resumed_from"] == "checkpoint-1"
    assert second["global_step"] == 2

    a, b = _losses(runs / "whole", "sft-main-smoke"), _losses(runs / "split", "sft-main-smoke")
    assert b[2] == pytest.approx(a[2], rel=1e-4)
    assert (tmp_path / "split" / "adapter").is_dir()
