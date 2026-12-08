"""Unit tests for the T4 probe summarizer (pure Python)."""

from __future__ import annotations

from pathlib import Path

from toolsmith.probe.records import StageResult, write_json
from toolsmith.probe.summarize import summarize, to_markdown


def _grpo(model: str, fast: bool) -> StageResult:
    steps = [
        # warm-up step: excluded from max and full-row times
        {"step": 1, "step_time": 90.0, "unsloth/zero_advantage_rows_skipped": 0.0},
        {"step": 2, "step_time": 12.0, "unsloth/zero_advantage_rows_skipped": 0.75},
        {"step": 3, "step_time": 30.0, "unsloth/zero_advantage_rows_skipped": 0.0},
        {
            "step": 4,
            "step_time": 14.0,
            "unsloth/zero_advantage_rows_skipped": 0.5,
            "num_tokens": 4000.0,
        },
    ]
    if fast:
        for i, h in enumerate(steps):
            h["sampling/sampling_logp_difference/mean"] = 0.001 * (i + 1)
    return StageResult(
        model=model,
        stage="grpo",
        backend="unsloth",
        smoke=False,
        ok=True,
        forced_float32=True,
        model_dtype="torch.float16",
        seconds_per_step_median=14.0,
        log_history=[*steps, {"train_runtime": 1.0}],
        all_losses_finite=True,
        all_grad_norms_finite=True,
        extra={"wall_seconds": 100.0},
    )


def test_summarize_grpo_and_serve(tmp_path: Path) -> None:
    write_json(_grpo("m", fast=False), tmp_path / "m" / "grpo.json")
    write_json(_grpo("m", fast=True), tmp_path / "m" / "grpo_fast.json")
    serve = StageResult(
        model="m",
        stage="serve",
        backend="vllm",
        smoke=False,
        ok=True,
        config={"tool_call_parser": "qwen3_coder"},
        tokens_per_second=400.0,
        extra={
            "startup_seconds": 50.0,
            "tool_checks": [{"tool_calls": ["b", "a"]}, {"tool_calls": ["a"]}],
            "tool_calls_parsed": "2/2",
            "load": {"wall_seconds": 10.0, "requests_per_second": 6.0},
        },
    )
    write_json(serve, tmp_path / "m" / "serve.json")
    (tmp_path / "env").mkdir()
    (tmp_path / "env" / "env.json").write_text('{"python": "3.13"}', encoding="utf-8")

    s = summarize(tmp_path)

    plain, fast = s.train
    assert plain.run == "grpo" and fast.run == "grpo_fast"
    assert plain.full_row_step_seconds == [30.0]  # warm-up step 1 excluded
    assert plain.max_step_seconds == 30.0
    assert plain.mean_rows_skipped == round(1.25 / 4, 3)
    assert plain.tokens_per_step == 1000.0
    assert plain.vllm_sampler_logp_diff_mean is None
    assert fast.vllm_sampler_logp_diff_mean == 0.0025
    assert s.serve[0].tools_chosen == ["a", "b"]
    assert s.stage_wall_seconds_total == 260.0
    assert "| m | grpo_fast |" in to_markdown(s)
