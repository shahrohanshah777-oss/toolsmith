"""LoRA adapters get the full model's weight names before vLLM serves them."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from toolsmith.train.adapter import prepare, rename


def test_text_only_names_gain_the_language_model_prefix() -> None:
    k = "base_model.model.model.layers.3.self_attn.q_proj.lora_A.weight"
    assert (
        rename(k) == "base_model.model.model.language_model.layers.3.self_attn.q_proj.lora_A.weight"
    )
    full = "base_model.model.model.language_model.layers.3.mlp.up_proj.lora_B.weight"
    assert rename(full) == full


def test_prepare_copies_the_adapter_and_keeps_its_tensors(tmp_path: Path) -> None:
    torch = pytest.importorskip("torch")
    st = pytest.importorskip("safetensors.torch")
    src, dst = tmp_path / "src", tmp_path / "dst"
    src.mkdir()
    a = torch.arange(6, dtype=torch.float32).reshape(2, 3)
    st.save_file({"base_model.model.model.layers.0.mlp.up_proj.lora_A.weight": a},
                 str(src / "adapter_model.safetensors"))  # fmt: skip
    (src / "adapter_config.json").write_text(json.dumps({"r": 16, "target_modules": ["up_proj"]}))
    report = prepare(src, dst)
    out = st.load_file(str(dst / "adapter_model.safetensors"))
    assert report["renamed"] == 1
    assert torch.equal(
        out["base_model.model.model.language_model.layers.0.mlp.up_proj.lora_A.weight"], a
    )
    assert (dst / "adapter_config.json").exists()
