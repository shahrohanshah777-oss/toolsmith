"""Smoke test: the probe's SFT and GRPO stages run end to end on CPU with a tiny random model.

Skipped unless the ML CPU stack (torch, transformers, trl, peft, datasets) is installed, and needs
network access to fetch tokenizer and config files from the Hugging Face Hub.
"""

from __future__ import annotations

import json
from pathlib import Path

import pytest

pytestmark = pytest.mark.smoke

for _mod in ("torch", "transformers", "trl", "peft", "datasets"):
    pytest.importorskip(_mod)

from toolsmith.probe.t4_feasibility import main  # noqa: E402

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "probe" / "t4_feasibility.yaml"


@pytest.mark.parametrize("model", ["Qwen/Qwen3.5-0.8B", "Qwen/Qwen3-1.7B"])
@pytest.mark.parametrize("stage", ["sft", "grpo"])
def test_stage_runs_on_cpu(model: str, stage: str, tmp_path: Path) -> None:
    code = main(
        [
            "--stage",
            stage,
            "--model",
            model,
            "--smoke",
            "--config",
            str(CONFIG),
            "--out",
            str(tmp_path),
        ]
    )
    record = json.loads((tmp_path / model.replace("/", "__") / f"{stage}_smoke.json").read_text())
    assert record["error"] is None, record["error"]
    assert code == 0
    assert len(record["steps"]) >= 2
