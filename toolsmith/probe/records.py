"""Pydantic records written by the probes, so every Phase 0 number traces to a file."""

from __future__ import annotations

import json
from pathlib import Path
from typing import Any, Literal

from pydantic import BaseModel, Field


class EnvReport(BaseModel):
    """Hardware and software facts for one probe session."""

    python: str
    platform: str
    torch: str | None = None
    cuda: str | None = None
    gpus: list[str] = Field(default_factory=list)
    compute_capability: list[str] = Field(default_factory=list)
    bf16_supported: bool | None = None
    packages: dict[str, str] = Field(default_factory=dict)


class StepTiming(BaseModel):
    step: int
    seconds: float


class StageResult(BaseModel):
    """Outcome of one probe stage (SFT or GRPO) for one model."""

    model: str
    stage: Literal["sft", "grpo", "serve"]
    backend: Literal["unsloth", "trl", "vllm"]
    smoke: bool
    ok: bool
    error: str | None = None
    config: dict[str, Any] = Field(default_factory=dict)
    # Precision actually used. For Unsloth, `forced_float32` is its UNSLOTH_FORCE_FLOAT32 flag.
    model_dtype: str | None = None
    forced_float32: bool | None = None
    steps: list[StepTiming] = Field(default_factory=list)
    seconds_per_step_median: float | None = None
    peak_gpu_memory_gb: float | None = None
    tokens_per_second: float | None = None
    log_history: list[dict[str, Any]] = Field(default_factory=list)
    all_losses_finite: bool | None = None
    all_grad_norms_finite: bool | None = None
    extra: dict[str, Any] = Field(default_factory=dict)


def write_json(record: BaseModel, path: Path) -> None:
    """Write a record as pretty JSON, creating parent directories."""
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(record.model_dump(mode="json"), indent=2) + "\n", encoding="utf-8")
