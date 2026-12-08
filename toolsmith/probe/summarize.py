"""Summarize the Phase 0 T4 probe results into tables.

Reads the `StageResult` JSON files under `results/phase0/t4_probe/<model>/` and writes
`summary.md` and `summary.json` next to them. Every number in the Phase 0 docs about GPU speed and
memory comes from these two files.

One derived measure needs explaining. Unsloth's GRPO skips completion rows whose advantage is zero
(`unsloth/zero_advantage_rows_skipped`), which happens when all completions in a group get the same
reward. The probe's reward (valid tool call or not) was often the same for the whole group, so most
steps trained on only a quarter of the rows and the median step time understates the cost of real
RL, where we want reward variance in every group. `full_row_step_seconds` lists the times of steps
where no rows were skipped, and `max_step_seconds` is the slowest step after the first (warm-up)
step; the compute plan uses the latter as the conservative per-step cost.

    python -m toolsmith.probe.summarize --dir results/phase0/t4_probe
"""

from __future__ import annotations

import argparse
import json
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from toolsmith.probe.records import StageResult

SKIPPED_KEY = "unsloth/zero_advantage_rows_skipped"
# Logged by TRL only when a separate sampler (vLLM) generated the rollouts; it compares the
# sampler's log-probabilities with the trainer's.
SAMPLER_KEY = "sampling/sampling_logp_difference/mean"


class TrainRow(BaseModel):
    model: str
    run: str
    ok: bool
    unsloth_float32_mode: bool | None
    first_param_dtype: str | None
    seconds_per_step_median: float | None
    peak_gpu_memory_gb: float | None
    tokens_per_second: float | None
    finite: bool | None
    # GRPO only
    mean_rows_skipped: float | None = None
    full_row_step_seconds: list[float] | None = None
    max_step_seconds: float | None = None
    tokens_per_step: float | None = None
    vllm_sampler_logp_diff_mean: float | None = None
    error: str | None = None


class ServeRow(BaseModel):
    model: str
    ok: bool
    tool_call_parser: str | None
    tool_calls_parsed: str | None
    tools_chosen: list[str]
    startup_seconds: float | None
    requests_per_second: float | None
    latency_p50_s: float | None
    latency_p95_s: float | None
    generation_tokens_per_second: float | None
    error: str | None = None


class ProbeSummary(BaseModel):
    train: list[TrainRow]
    serve: list[ServeRow]
    stage_wall_seconds_total: float


def _step_logs(r: StageResult) -> list[dict[str, Any]]:
    return [h for h in r.log_history if "step_time" in h]


def train_row(run: str, r: StageResult) -> TrainRow:
    row = TrainRow(
        model=r.model,
        run=run,
        ok=r.ok,
        unsloth_float32_mode=r.forced_float32,
        first_param_dtype=r.model_dtype,
        seconds_per_step_median=r.seconds_per_step_median,
        peak_gpu_memory_gb=r.peak_gpu_memory_gb,
        tokens_per_second=r.tokens_per_second,
        finite=None
        if r.all_losses_finite is None
        else bool(r.all_losses_finite and r.all_grad_norms_finite),
        error=r.error.splitlines()[0][:200] if r.error else None,
    )
    steps = _step_logs(r)
    if r.stage == "grpo" and steps:
        after_warmup = steps[1:]
        skipped = [float(h.get(SKIPPED_KEY, 0.0)) for h in steps]
        row.mean_rows_skipped = round(sum(skipped) / len(skipped), 3)
        row.full_row_step_seconds = [
            round(float(h["step_time"]), 1) for h in after_warmup if h.get(SKIPPED_KEY, 0.0) == 0
        ]
        row.max_step_seconds = round(max(float(h["step_time"]) for h in after_warmup), 1)
        if "num_tokens" in steps[-1]:
            row.tokens_per_step = round(float(steps[-1]["num_tokens"]) / len(steps), 0)
        diffs = [float(h[SAMPLER_KEY]) for h in steps if SAMPLER_KEY in h]
        if diffs:
            row.vllm_sampler_logp_diff_mean = round(sum(diffs) / len(diffs), 5)
    return row


def serve_row(r: StageResult) -> ServeRow:
    e = r.extra
    load = e.get("load", {})
    tools = sorted({t for c in e.get("tool_checks", []) for t in c.get("tool_calls", [])})
    return ServeRow(
        model=r.model,
        ok=r.ok,
        tool_call_parser=r.config.get("tool_call_parser"),
        tool_calls_parsed=e.get("tool_calls_parsed"),
        tools_chosen=tools,
        startup_seconds=e.get("startup_seconds"),
        requests_per_second=load.get("requests_per_second"),
        latency_p50_s=load.get("latency_p50_s"),
        latency_p95_s=load.get("latency_p95_s"),
        generation_tokens_per_second=r.tokens_per_second,
        error=r.error.splitlines()[0][:200] if r.error else None,
    )


def summarize(probe_dir: Path) -> ProbeSummary:
    train: list[TrainRow] = []
    serve: list[ServeRow] = []
    wall = 0.0
    for path in sorted(probe_dir.glob("*/*.json")):
        raw = json.loads(path.read_text(encoding="utf-8"))
        if "stage" not in raw:
            continue  # env.json
        r = StageResult.model_validate(raw)
        e = r.extra
        wall += float(e.get("wall_seconds") or 0.0)
        wall += float(e.get("startup_seconds") or 0.0) + float(
            e.get("load", {}).get("wall_seconds") or 0.0
        )
        if r.stage == "serve":
            serve.append(serve_row(r))
        else:
            train.append(train_row(path.stem, r))
    return ProbeSummary(train=train, serve=serve, stage_wall_seconds_total=round(wall, 1))


def _fmt(v: object) -> str:
    if v is None:
        return "n/a"
    if isinstance(v, list):
        return ", ".join(str(x) for x in v) if v else "none"
    return str(v)


def to_markdown(s: ProbeSummary) -> str:
    lines = [
        "# T4 probe summary",
        "",
        "Generated by `python -m toolsmith.probe.summarize` from the JSON files in this directory.",
        "One Tesla T4 (sm75). Configs: `configs/probe/t4_feasibility.yaml`.",
        "",
        "## Training (SFT and GRPO with Unsloth, 16-bit LoRA r=16)",
        "",
        "`_fast` = GRPO rollouts generated by vLLM through Unsloth (`fast_inference=True`).",
        "",
        "| Model | Run | OK | Unsloth fp32 mode | s/step (median) | Max s/step after warm-up "
        "| s/step, steps with no rows skipped | Mean rows skipped | Peak GPU GB | Tokens/s "
        "| Finite loss & grads | vLLM sampler logp diff |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for t in s.train:
        lines.append(
            f"| {t.model} | {t.run} | {t.ok} | {_fmt(t.unsloth_float32_mode)} "
            f"| {_fmt(t.seconds_per_step_median)} | {_fmt(t.max_step_seconds)} "
            f"| {_fmt(t.full_row_step_seconds)} | {_fmt(t.mean_rows_skipped)} "
            f"| {_fmt(t.peak_gpu_memory_gb)} | {_fmt(t.tokens_per_second)} | {_fmt(t.finite)} "
            f"| {_fmt(t.vllm_sampler_logp_diff_mean)} |"
        )
    lines += [
        "",
        "## Serving (vLLM, fp16, native tool-call parser)",
        "",
        "Load test: 64 requests at concurrency 16, max 256 new tokens.",
        "",
        "| Model | OK | Parser | Tool calls parsed | Tools chosen | Startup s | Req/s "
        "| p50 s | p95 s | Gen tokens/s |",
        "|---|---|---|---|---|---|---|---|---|---|",
    ]
    for v in s.serve:
        lines.append(
            f"| {v.model} | {v.ok} | {_fmt(v.tool_call_parser)} | {_fmt(v.tool_calls_parsed)} "
            f"| {_fmt(v.tools_chosen)} | {_fmt(v.startup_seconds)} "
            f"| {_fmt(v.requests_per_second)} | {_fmt(v.latency_p50_s)} "
            f"| {_fmt(v.latency_p95_s)} | {_fmt(v.generation_tokens_per_second)} |"
        )
    errors = [f"- {t.model} {t.run}: {t.error}" for t in s.train if t.error]
    errors += [f"- {v.model} serve: {v.error}" for v in s.serve if v.error]
    lines += ["", "## Errors", "", *(errors or ["None."])]
    lines += [
        "",
        f"Sum of stage wall time (excludes installs and downloads): "
        f"{s.stage_wall_seconds_total} s.",
        "",
    ]
    return "\n".join(lines)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--dir", type=Path, default=Path("results/phase0/t4_probe"))
    args = parser.parse_args()
    s = summarize(args.dir)
    (args.dir / "summary.json").write_text(
        json.dumps(s.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8"
    )
    (args.dir / "summary.md").write_text(to_markdown(s), encoding="utf-8")
    print(to_markdown(s))


if __name__ == "__main__":
    main()
