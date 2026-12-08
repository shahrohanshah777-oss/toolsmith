"""Phase 0 feasibility probes.

These measure whether candidate base models can be fine-tuned (LoRA SFT) and trained with GRPO on a
free Kaggle T4, and served with vLLM tool calling, before the base model is chosen. The tools and
conversations in `fixtures.py` are synthetic stand-ins with roughly Planner-sized prompts; they
are not the Phase 1 tool spec and are never used for training or evaluation.
"""
