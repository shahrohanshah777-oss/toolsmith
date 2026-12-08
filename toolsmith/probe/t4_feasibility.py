"""Measure LoRA SFT and GRPO speed and memory for a candidate base model on a free T4.

One stage per process, because Unsloth patches libraries globally and sets process-wide flags:

    python -m toolsmith.probe.t4_feasibility --stage env  --out results/phase0/t4_probe
    python -m toolsmith.probe.t4_feasibility --stage sft  --model Qwen/Qwen3.5-2B
    python -m toolsmith.probe.t4_feasibility --stage grpo --model Qwen/Qwen3-1.7B [--fast-inference]

`--smoke` runs the same code path on CPU with plain TRL + PEFT and a tiny randomly initialised
model that shares the real model's architecture family and tokenizer. It checks the probe itself,
not the model, and finishes in a few minutes.

Every stage writes a JSON record (see `records.py`), including failures with their traceback, so a
failed probe still produces evidence.
"""

from __future__ import annotations

import argparse
import importlib.metadata
import os
import platform
import statistics
import sys
import time
import traceback
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel

from toolsmith.probe.fixtures import TOOL_NAMES, TOOLS, grpo_prompt_messages, sft_records
from toolsmith.probe.records import EnvReport, StageResult, StepTiming, write_json
from toolsmith.probe.toolcall import valid_call_reward

Backend = Literal["unsloth", "trl"]

PACKAGES = (
    "torch",
    "transformers",
    "trl",
    "peft",
    "datasets",
    "accelerate",
    "unsloth",
    "unsloth_zoo",
    "vllm",
    "bitsandbytes",
    "triton",
    "flash-linear-attention",
    "causal-conv1d",
)


# ----------------------------------------------------------------------------- config


class ModelSettings(BaseModel):
    text_only: bool = False
    tool_call_parser: str
    language_model_only: bool = False


class SFTSettings(BaseModel):
    n_examples: int
    max_seq_length: int
    lora_rank: int
    lora_alpha: int
    batch_size: int
    grad_accum: int
    max_steps: int
    learning_rate: float
    assistant_only_loss: bool


class GRPOSettings(BaseModel):
    n_prompts: int
    num_generations: int
    batch_size: int
    grad_accum: int
    max_completion_length: int
    max_steps: int
    learning_rate: float
    temperature: float
    gpu_memory_utilization: float


class ServeSettings(BaseModel):
    max_model_len: int
    gpu_memory_utilization: float
    n_tool_checks: int
    n_load_requests: int
    concurrency: int
    max_tokens: int


class SmokeSettings(BaseModel):
    n_examples: int
    max_seq_length: int
    sft_steps: int
    grpo_steps: int
    num_generations: int
    max_completion_length: int


class ProbeConfig(BaseModel):
    seed: int
    models: dict[str, ModelSettings]
    sft: SFTSettings
    grpo: GRPOSettings
    serve: ServeSettings
    smoke: SmokeSettings


def load_config(path: Path) -> ProbeConfig:
    return ProbeConfig.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


def apply_smoke(cfg: ProbeConfig) -> ProbeConfig:
    """Shrink every size so the stage runs on CPU in about a minute."""
    s = cfg.smoke
    sft = cfg.sft.model_copy(
        update={
            "n_examples": s.n_examples,
            "max_seq_length": s.max_seq_length,
            "max_steps": s.sft_steps,
            "batch_size": 1,
            "grad_accum": 2,
            "lora_rank": 4,
            "lora_alpha": 4,
        }
    )
    grpo = cfg.grpo.model_copy(
        update={
            "n_prompts": s.n_examples,
            "num_generations": s.num_generations,
            "batch_size": s.num_generations,
            "grad_accum": 1,
            "max_completion_length": s.max_completion_length,
            "max_steps": s.grpo_steps,
        }
    )
    return cfg.model_copy(update={"sft": sft, "grpo": grpo})


# ----------------------------------------------------------------------------- env


def package_versions() -> dict[str, str]:
    versions = {}
    for name in PACKAGES:
        try:
            versions[name] = importlib.metadata.version(name)
        except importlib.metadata.PackageNotFoundError:
            continue
    return versions


def env_report() -> EnvReport:
    report = EnvReport(
        python=sys.version.split()[0], platform=platform.platform(), packages=package_versions()
    )
    try:
        import torch
    except ImportError:
        return report
    report.torch = torch.__version__
    report.cuda = torch.version.cuda
    if torch.cuda.is_available():
        for i in range(torch.cuda.device_count()):
            report.gpus.append(torch.cuda.get_device_name(i))
            major, minor = torch.cuda.get_device_capability(i)
            report.compute_capability.append(f"{major}.{minor}")
        report.bf16_supported = bool(torch.cuda.is_bf16_supported())
    return report


# ----------------------------------------------------------------------------- models


def tiny_model_from(model_name: str, seed: int) -> Any:
    """A randomly initialised model with the real config's architecture, shrunk to ~20M params
    (mostly the 150k-250k-token embedding). Used only by --smoke."""
    import torch
    from transformers import AutoConfig, AutoModelForCausalLM

    torch.manual_seed(seed)
    config = AutoConfig.from_pretrained(model_name)
    text = getattr(config, "text_config", None) or config
    shrink: dict[str, Any] = {
        "hidden_size": 64,
        "intermediate_size": 128,
        "num_hidden_layers": 4,
        "num_attention_heads": 2,
        "num_key_value_heads": 1,
        "head_dim": 32,
    }
    layer_types = getattr(text, "layer_types", None)
    if layer_types is not None and "linear_attention" not in layer_types:
        shrink["layer_types"] = [layer_types[0]] * shrink["num_hidden_layers"]
    elif layer_types is not None:
        # Keep the hybrid pattern: three linear-attention layers then one full-attention layer.
        shrink |= {
            "layer_types": ["linear_attention"] * 3 + ["full_attention"],
            "linear_num_key_heads": 2,
            "linear_num_value_heads": 2,
            "linear_key_head_dim": 16,
            "linear_value_head_dim": 16,
        }
    for key, value in shrink.items():
        setattr(text, key, value)
    return AutoModelForCausalLM.from_config(text, dtype=torch.float32)


def load_unsloth(
    model_name: str,
    settings: ModelSettings,
    max_seq_length: int,
    lora_rank: int,
    lora_alpha: int,
    seed: int,
    fast_inference: bool,
    gpu_memory_utilization: float,
) -> tuple[Any, Any]:
    # Unsloth must be imported before transformers/trl so its patches apply.
    from unsloth import FastLanguageModel

    kwargs: dict[str, Any] = {
        "model_name": model_name,
        "max_seq_length": max_seq_length,
        "dtype": None,  # Unsloth picks fp16 on T4, or float32 for archs it forces
        "load_in_4bit": False,  # Unsloth advises against QLoRA for Qwen3.5
        "load_in_16bit": True,
        "fast_inference": fast_inference,
        "max_lora_rank": lora_rank,
        "random_state": seed,
    }
    if fast_inference:
        kwargs["gpu_memory_utilization"] = gpu_memory_utilization
    if settings.text_only:
        kwargs["text_only"] = True
    model, tokenizer = FastLanguageModel.from_pretrained(**kwargs)
    model = FastLanguageModel.get_peft_model(
        model,
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        use_gradient_checkpointing="unsloth",
        random_state=seed,
    )
    return model, tokenizer


def load_trl(
    model_name: str, lora_rank: int, lora_alpha: int, seed: int, smoke: bool
) -> tuple[Any, Any]:
    import torch
    from peft import LoraConfig, get_peft_model
    from transformers import AutoModelForCausalLM, AutoTokenizer

    tokenizer = AutoTokenizer.from_pretrained(model_name)
    if smoke:
        model = tiny_model_from(model_name, seed)
    else:
        dtype = torch.bfloat16 if torch.cuda.is_bf16_supported() else torch.float16
        model = AutoModelForCausalLM.from_pretrained(model_name, dtype=dtype, device_map="auto")
    lora = LoraConfig(
        r=lora_rank,
        lora_alpha=lora_alpha,
        lora_dropout=0.0,
        target_modules="all-linear",
        task_type="CAUSAL_LM",
    )
    return get_peft_model(model, lora), tokenizer


def precision_flags(backend: Backend, smoke: bool) -> dict[str, bool]:
    """fp16 on T4, bf16 where supported, neither on CPU."""
    if smoke:
        return {"fp16": False, "bf16": False, "use_cpu": True}
    if backend == "unsloth":
        from unsloth import is_bfloat16_supported

        bf16 = bool(is_bfloat16_supported())
    else:
        import torch

        bf16 = bool(torch.cuda.is_bf16_supported())
    return {"fp16": not bf16, "bf16": bf16}


# ----------------------------------------------------------------------------- timing helpers


def make_timer_callback(sink: list[StepTiming]) -> Any:
    from transformers import TrainerCallback

    class StepTimer(TrainerCallback):  # type: ignore[misc]
        """Records wall-clock seconds per optimizer step."""

        def __init__(self) -> None:
            self._t0 = 0.0

        def on_step_begin(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
            self._t0 = time.perf_counter()

        def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> None:
            sink.append(StepTiming(step=state.global_step, seconds=time.perf_counter() - self._t0))

    return StepTimer()


def reset_peak_memory() -> None:
    try:
        import torch

        if torch.cuda.is_available():
            torch.cuda.reset_peak_memory_stats()
    except ImportError:
        pass


def peak_memory_gb() -> float | None:
    try:
        import torch
    except ImportError:
        return None
    if not torch.cuda.is_available():
        return None
    peak_bytes = max(
        int(torch.cuda.max_memory_reserved(i)) for i in range(torch.cuda.device_count())
    )
    return round(peak_bytes / 2**30, 2)


def summarize(result: StageResult, trainer: Any, model: Any) -> None:
    """Fill timing, memory, precision and finiteness fields from a finished trainer."""
    import math

    result.log_history = list(trainer.state.log_history)
    # Skip the first step: it includes kernel compilation (slow on T4, per Unsloth's docs).
    timed = [s.seconds for s in result.steps[1:]] or [s.seconds for s in result.steps]
    result.seconds_per_step_median = round(statistics.median(timed), 3) if timed else None
    result.peak_gpu_memory_gb = peak_memory_gb()
    result.model_dtype = str(next(model.parameters()).dtype)
    result.forced_float32 = os.environ.get("UNSLOTH_FORCE_FLOAT32") == "1"
    losses = [h["loss"] for h in result.log_history if "loss" in h]
    norms = [h["grad_norm"] for h in result.log_history if "grad_norm" in h]
    result.all_losses_finite = all(math.isfinite(x) for x in losses) if losses else None
    result.all_grad_norms_finite = all(math.isfinite(x) for x in norms) if norms else None


# ----------------------------------------------------------------------------- stages


def run_sft(
    cfg: ProbeConfig, model_name: str, backend: Backend, smoke: bool, out_dir: Path
) -> StageResult:
    s = cfg.sft
    result = StageResult(
        model=model_name, stage="sft", backend=backend, smoke=smoke, ok=False, config=s.model_dump()
    )
    if backend == "unsloth":
        model, tokenizer = load_unsloth(
            model_name,
            cfg.models[model_name],
            s.max_seq_length,
            s.lora_rank,
            s.lora_alpha,
            cfg.seed,
            False,
            0.0,
        )
    else:
        model, tokenizer = load_trl(model_name, s.lora_rank, s.lora_alpha, cfg.seed, smoke)

    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    dataset = Dataset.from_list(sft_records(s.n_examples, cfg.seed))

    def build(assistant_only_loss: bool) -> Any:
        args = SFTConfig(
            output_dir=str(out_dir / "_trainer"),
            per_device_train_batch_size=s.batch_size,
            gradient_accumulation_steps=s.grad_accum,
            max_steps=s.max_steps,
            learning_rate=s.learning_rate,
            logging_steps=1,
            max_length=s.max_seq_length,
            assistant_only_loss=assistant_only_loss,
            packing=False,
            report_to="none",
            save_strategy="no",
            seed=cfg.seed,
            **precision_flags(backend, smoke),
        )
        return SFTTrainer(
            model=model,
            args=args,
            train_dataset=dataset,
            processing_class=tokenizer,
            callbacks=[make_timer_callback(result.steps)],
        )

    try:
        trainer = build(s.assistant_only_loss)
        result.extra["assistant_only_loss"] = s.assistant_only_loss
    except Exception as exc:  # record why, then measure speed without masking
        if not s.assistant_only_loss:
            raise
        result.extra["assistant_only_loss_error"] = f"{type(exc).__name__}: {exc}"[:2000]
        result.extra["assistant_only_loss"] = False
        trainer = build(False)

    lengths = [len(ids) for ids in trainer.train_dataset["input_ids"]]
    result.extra["token_length_mean"] = round(statistics.mean(lengths), 1)
    result.extra["token_length_max"] = max(lengths)
    reset_peak_memory()
    trainer.train()
    summarize(result, trainer, model)
    if result.seconds_per_step_median:
        tokens_per_step = statistics.mean(lengths) * s.batch_size * s.grad_accum
        result.tokens_per_second = round(tokens_per_step / result.seconds_per_step_median, 1)
    result.ok = bool(result.all_losses_finite)
    return result


def run_grpo(
    cfg: ProbeConfig,
    model_name: str,
    backend: Backend,
    smoke: bool,
    fast_inference: bool,
    out_dir: Path,
) -> StageResult:
    g = cfg.grpo
    result = StageResult(
        model=model_name,
        stage="grpo",
        backend=backend,
        smoke=smoke,
        ok=False,
        config=g.model_dump() | {"fast_inference": fast_inference},
    )
    max_seq = 2048 if not smoke else cfg.smoke.max_seq_length
    if backend == "unsloth":
        model, tokenizer = load_unsloth(
            model_name,
            cfg.models[model_name],
            max_seq,
            cfg.sft.lora_rank,
            cfg.sft.lora_alpha,
            cfg.seed,
            fast_inference,
            g.gpu_memory_utilization,
        )
    else:
        model, tokenizer = load_trl(
            model_name, cfg.sft.lora_rank, cfg.sft.lora_alpha, cfg.seed, smoke
        )

    from datasets import Dataset
    from trl import GRPOConfig, GRPOTrainer

    # Prompts are pre-rendered strings with the tool schemas inside, so GRPO treats them as plain
    # text and does not try to execute tools itself.
    text_tok = getattr(tokenizer, "tokenizer", tokenizer)  # processors wrap a tokenizer
    prompts = [
        text_tok.apply_chat_template(
            m, tools=TOOLS, add_generation_prompt=True, tokenize=False, enable_thinking=False
        )
        for m in grpo_prompt_messages(g.n_prompts, cfg.seed)
    ]
    dataset = Dataset.from_dict({"prompt": prompts})

    def tool_call_reward(completions: list[str], **_: Any) -> list[float]:
        return [valid_call_reward(c, TOOL_NAMES) for c in completions]

    extra: dict[str, Any] = {}
    if backend == "trl":
        extra["use_vllm"] = False
    args = GRPOConfig(
        output_dir=str(out_dir / "_trainer"),
        per_device_train_batch_size=g.batch_size,
        gradient_accumulation_steps=g.grad_accum,
        num_generations=g.num_generations,
        max_completion_length=g.max_completion_length,
        max_steps=g.max_steps,
        learning_rate=g.learning_rate,
        temperature=g.temperature,
        logging_steps=1,
        report_to="none",
        save_strategy="no",
        seed=cfg.seed,
        **precision_flags(backend, smoke),
        **extra,
    )
    trainer = GRPOTrainer(
        model=model,
        reward_funcs=[tool_call_reward],
        args=args,
        train_dataset=dataset,
        processing_class=tokenizer,
        callbacks=[make_timer_callback(result.steps)],
    )
    reset_peak_memory()
    trainer.train()
    summarize(result, trainer, model)
    rewards = [h["reward"] for h in result.log_history if "reward" in h]
    lengths = [
        h["completions/mean_length"] for h in result.log_history if "completions/mean_length" in h
    ]
    result.extra["reward_mean_per_step"] = rewards
    result.extra["completion_mean_length_per_step"] = lengths
    if result.seconds_per_step_median and lengths:
        completions_per_step = g.batch_size * g.grad_accum
        result.tokens_per_second = round(
            statistics.mean(lengths) * completions_per_step / result.seconds_per_step_median, 1
        )
    result.ok = bool(result.all_losses_finite) and result.all_grad_norms_finite is not False
    return result


# ----------------------------------------------------------------------------- CLI


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="T4 feasibility probe (Phase 0).")
    parser.add_argument("--stage", choices=["env", "sft", "grpo"], required=True)
    parser.add_argument("--model", help="Hugging Face repo id; must be listed in the config")
    parser.add_argument(
        "--backend",
        choices=["unsloth", "trl"],
        default=None,
        help="default: unsloth on GPU, trl with --smoke",
    )
    parser.add_argument(
        "--fast-inference",
        action="store_true",
        help="GRPO rollouts with vLLM through Unsloth (needs vllm installed)",
    )
    parser.add_argument("--smoke", action="store_true", help="CPU, tiny model, few steps")
    parser.add_argument("--config", type=Path, default=Path("configs/probe/t4_feasibility.yaml"))
    parser.add_argument("--out", type=Path, default=Path("results/phase0/t4_probe"))
    args = parser.parse_args(argv)

    if args.stage == "env":
        report = env_report()
        write_json(report, args.out / "env.json")
        print(report.model_dump_json(indent=2))
        return 0

    cfg = load_config(args.config)
    if args.model not in cfg.models:
        parser.error(f"--model must be one of {sorted(cfg.models)}")
    if args.smoke:
        cfg = apply_smoke(cfg)
    backend: Backend = args.backend or ("trl" if args.smoke else "unsloth")
    suffix = "_fast" if args.fast_inference else ""
    suffix += "_smoke" if args.smoke else ""
    out_dir = args.out / args.model.replace("/", "__")
    record_path = out_dir / f"{args.stage}{suffix}.json"

    started = time.perf_counter()
    try:
        if args.stage == "sft":
            result = run_sft(cfg, args.model, backend, args.smoke, out_dir)
        else:
            result = run_grpo(cfg, args.model, backend, args.smoke, args.fast_inference, out_dir)
    except Exception as exc:
        result = StageResult(
            model=args.model,
            stage=args.stage,
            backend=backend,
            smoke=args.smoke,
            ok=False,
            error=f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-4000:]}",
            peak_gpu_memory_gb=peak_memory_gb(),
        )
    result.extra["wall_seconds"] = round(time.perf_counter() - started, 1)
    write_json(result, record_path)
    print(
        f"[{'OK' if result.ok else 'FAILED'}] {args.model} {args.stage}{suffix}: "
        f"{result.seconds_per_step_median} s/step, peak {result.peak_gpu_memory_gb} GB, "
        f"dtype {result.model_dtype}, forced_float32={result.forced_float32} -> {record_path}"
    )
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
