"""Importing toolsmith must not pull in GPU-only or heavy ML libraries (CLAUDE.md section 2)."""

from __future__ import annotations

import pkgutil
import subprocess
import sys

import toolsmith

HEAVY = (
    "torch", "vllm", "unsloth", "unsloth_zoo", "trl", "peft", "transformers", "datasets",
    "gradio", "bfcl_eval",  # UI and BFCL: imported lazily, only by the commands that need them
)  # fmt: skip


def all_modules() -> list[str]:
    return [m.name for m in pkgutil.walk_packages(toolsmith.__path__, prefix="toolsmith.")]


def test_package_has_modules() -> None:
    assert "toolsmith.probe.t4_feasibility" in all_modules()


def test_no_heavy_imports_at_import_time() -> None:
    # A fresh interpreter, so libraries imported by other tests can't hide a violation.
    code = (
        "import importlib, sys\n"
        f"for name in {all_modules()!r}:\n"
        "    importlib.import_module(name)\n"
        f"bad = sorted(m for m in {HEAVY!r} if m in sys.modules)\n"
        "print(','.join(bad))\n"
    )
    out = subprocess.run([sys.executable, "-c", code], capture_output=True, text=True, check=True)
    assert out.stdout.strip() == "", f"heavy modules imported at import time: {out.stdout}"
