"""Prepare a LoRA adapter for vLLM: copy it, naming its weights the way vLLM expects.

    python -m toolsmith.train.adapter <adapter-or-checkpoint-dir> <out-dir>

Qwen3.5-2B is a vision-language checkpoint (`Qwen3_5ForConditionalGeneration`), whose text weights
are named `model.language_model.layers.*`. vLLM serves it with `--language-model-only` and maps
those names onto its own (vLLM 0.34.0, `model_executor/models/qwen3_vl.py`, `hf_to_vllm_mapper`:
`model.language_model.` -> `language_model.model.`). LoRA weights go through the same mapping.
Unsloth trains with `text_only=True` and may save the adapter under text-only names
(`model.layers.*`), which that mapping would not match. This copies the adapter and, if needed,
inserts `language_model.` so every LoRA weight targets the module it was trained on. The adapter's
tensors are not changed.
"""

from __future__ import annotations

import json
import shutil
import sys
from pathlib import Path

FILE = "adapter_model.safetensors"
TEXT_ONLY = "base_model.model.model.layers."
FULL = "base_model.model.model.language_model.layers."


def rename(key: str) -> str:
    return FULL + key[len(TEXT_ONLY) :] if key.startswith(TEXT_ONLY) else key


def prepare(src: Path, dst: Path) -> dict[str, object]:
    from safetensors.torch import load_file, save_file  # lazy: GPU/ML environments only

    if not (src / FILE).exists():
        raise FileNotFoundError(f"{src / FILE} not found")
    dst.mkdir(parents=True, exist_ok=True)
    for f in src.iterdir():
        if f.is_file() and f.name != FILE:
            shutil.copy(f, dst / f.name)
    tensors = load_file(str(src / FILE))
    renamed = {rename(k): v for k, v in tensors.items()}
    save_file(renamed, str(dst / FILE), metadata={"format": "pt"})
    changed = sum(1 for k in tensors if rename(k) != k)
    config = json.loads((src / "adapter_config.json").read_text())
    report = {
        "tensors": len(tensors),
        "renamed": changed,
        "example_key": next(iter(renamed)),
        "rank": config.get("r"),
        "target_modules": config.get("target_modules"),
    }
    print(json.dumps(report, indent=1))
    return report


if __name__ == "__main__":
    if len(sys.argv) != 3:
        sys.exit(__doc__)
    prepare(Path(sys.argv[1]), Path(sys.argv[2]))
