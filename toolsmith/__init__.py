"""Toolsmith: Planner-Bench and a ~2B tool-using agent trained with SFT and verifiable-reward RL.

Importing this package (or any submodule) must never import GPU-only libraries such as torch,
vllm, unsloth or trl. Those are imported lazily inside the functions that need them, so unit tests
and smoke mode run on a CPU-only Windows machine. `tests/test_imports.py` enforces this.
"""

__version__ = "0.0.1"
