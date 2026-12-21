"""Supervised fine-tuning run (Phase 5): LoRA on the Planner data, optionally mixed with xLAM.

    python -m toolsmith.train.sft --config configs/train/sft_main.yaml          # GPU (Unsloth)
    python -m toolsmith.train.sft --config configs/train/sft_main.yaml --smoke  # CPU, tiny model

Rows come from `toolsmith.train.rows`: tokenized with the base model's own chat template at the
pinned revision, exactly as an OpenAI-compatible server renders them at inference (CLAUDE.md rule
4.5), with loss on the trained assistant turns only. Rows are built with the Hugging Face tokenizer,
not the one Unsloth returns, because Unsloth may patch chat templates; the two are checked to
tokenize alike.

The run checkpoints every `save_steps` into `--work-dir` and resumes from the latest checkpoint
there, so a long run can span several free GPU sessions. Everything needed to trace a result is
written to `results/runs/<run_id>/`: the config, git commit, data hashes, row statistics, package
versions, GPU, wall time, peak memory and the loss curve (`log_history.jsonl`).

`--smoke` runs the same code path on CPU in a few minutes: a randomly initialised model shrunk
from the real config (the real tokenizer and template), a handful of rows and two steps.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, Field

from toolsmith.data.sft import SFTExample
from toolsmith.train.rows import IGNORE, Row, build_rows, planner_rows

ROOT = Path(__file__).resolve().parents[2]


class ModelCfg(BaseModel):
    name: str = "Qwen/Qwen3.5-2B"
    revision: str = Field(description="Hugging Face commit; rows and weights both use it")
    text_only: bool = True  # Qwen3.5 ships a vision encoder; Planner is text only


class DataCfg(BaseModel):
    planner: Path = Path("data/train/sft_dedup.jsonl")
    planner_fraction: float = Field(default=1.0, gt=0, le=1, description="data-size ablation")
    multi_fraction: float = Field(default=1.0, ge=0, le=1, description="share of multi-turn kept")
    xlam: Path | None = None
    xlam_share: float = Field(
        default=0.0, ge=0, lt=1, description="share of examples that are xLAM"
    )


class LoraCfg(BaseModel):
    rank: int = 16
    alpha: int = 16
    dropout: float = 0.0


class TrainCfg(BaseModel):
    epochs: float = 2
    learning_rate: float = 2e-4
    lr_scheduler: str = "cosine"
    warmup: float = Field(default=0.03, description="ratio of total steps if < 1, else steps")
    batch_size: int = 1
    grad_accum: int = 8
    max_length: int = 4864
    weight_decay: float = 0.0
    max_grad_norm: float = 1.0
    optim: str = "adamw_torch"  # set explicitly: the default differs between transformers 5.x
    precision: Literal["fp16", "bf16"] = "fp16"  # T4 has no bf16 (docs/decisions.md, Phase 0)
    save_steps: int = 50
    save_total_limit: int = 2
    logging_steps: int = 5


class SmokeCfg(BaseModel):
    planner_examples: int = 4
    xlam_examples: int = 2
    max_steps: int = 2


class RunCfg(BaseModel):
    run_id: str
    seed: int = 3407
    model: ModelCfg
    data: DataCfg = DataCfg()
    lora: LoraCfg = LoraCfg()
    train: TrainCfg = TrainCfg()
    smoke: SmokeCfg = SmokeCfg()


def load_config(path: Path) -> RunCfg:
    return RunCfg.model_validate(yaml.safe_load(path.read_text(encoding="utf-8")))


# ----------------------------------------------------------------------------- data


def read_jsonl(path: Path) -> list[str]:
    return [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def select_planner(examples: list[SFTExample], data: DataCfg, seed: int) -> list[SFTExample]:
    """The data-size and multi-turn-share ablations: seeded subsets, nested across fractions."""
    rng = random.Random(f"{seed}:planner")
    order = sorted(examples, key=lambda e: e.id)
    rng.shuffle(order)
    order = order[: round(len(order) * data.planner_fraction)]
    if data.multi_fraction < 1:
        multi = [e for e in order if e.kind == "multi"]
        keep = {e.id for e in multi[: round(len(multi) * data.multi_fraction)]}
        order = [e for e in order if e.kind != "multi" or e.id in keep]
    return order


def select_xlam(
    records: list[dict[str, Any]], n_planner: int, share: float
) -> list[dict[str, Any]]:
    """The first records of the (already seeded) sample, so xLAM makes up `share` of examples."""
    n = round(n_planner * share / (1 - share))
    if n > len(records):
        raise ValueError(
            f"xlam_share {share} needs {n} xLAM records, the sample has {len(records)}"
        )
    return records[:n]


def build_dataset(cfg: RunCfg, tokenizer: Any, smoke: bool) -> tuple[list[Row], dict[str, Any]]:
    planner_path = ROOT / cfg.data.planner
    planner = [SFTExample.model_validate_json(ln) for ln in read_jsonl(planner_path)]
    planner = select_planner(planner, cfg.data, cfg.seed)
    xlam: list[dict[str, Any]] = []
    if smoke:
        planner = planner[: cfg.smoke.planner_examples]
    if cfg.data.xlam is not None and cfg.data.xlam_share > 0:
        records = [json.loads(ln) for ln in read_jsonl(ROOT / cfg.data.xlam)]
        xlam = (
            records[: cfg.smoke.xlam_examples]
            if smoke
            else select_xlam(records, len(planner), cfg.data.xlam_share)
        )
    rows = [r for ex in planner for r in planner_rows(ex, tokenizer)]
    rows += [
        r for x in xlam for r in build_rows(x["id"], x["messages"], [1], x["tools"], tokenizer)
    ]
    random.Random(f"{cfg.seed}:rows").shuffle(rows)
    lengths = [len(r.input_ids) for r in rows]
    if max(lengths) > cfg.train.max_length:
        raise ValueError(
            f"a row has {max(lengths)} tokens, above max_length {cfg.train.max_length}"
        )
    stats = {
        "planner_examples": len(planner),
        "planner_multi": sum(1 for e in planner if e.kind == "multi"),
        "xlam_examples": len(xlam),
        "rows": len(rows),
        "tokens": sum(lengths),
        "trained_tokens": sum(r.trained_tokens for r in rows),
        "max_row_tokens": max(lengths),
        "files": {
            cfg.data.planner.as_posix(): sha256(planner_path),
            **(
                {str(cfg.data.xlam): sha256(ROOT / cfg.data.xlam)} if xlam and cfg.data.xlam else {}
            ),
        },
    }
    return rows, stats


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


# ----------------------------------------------------------------------------- model


def load_tokenizer(cfg: RunCfg) -> Any:
    from transformers import AutoTokenizer

    return AutoTokenizer.from_pretrained(cfg.model.name, revision=cfg.model.revision)


def load_model(cfg: RunCfg, smoke: bool) -> tuple[Any, Any]:
    """(model with LoRA, the trainer's tokenizer)."""
    if smoke:
        from peft import LoraConfig, get_peft_model

        from toolsmith.probe.t4_feasibility import tiny_model_from

        lora = LoraConfig(r=cfg.lora.rank, lora_alpha=cfg.lora.alpha,
                          lora_dropout=cfg.lora.dropout, target_modules="all-linear",
                          task_type="CAUSAL_LM")  # fmt: skip
        return get_peft_model(tiny_model_from(cfg.model.name, cfg.seed), lora), load_tokenizer(cfg)
    # Unsloth must be imported before transformers/trl so its patches apply.
    from unsloth import FastLanguageModel

    model, tokenizer = FastLanguageModel.from_pretrained(
        model_name=cfg.model.name,
        revision=cfg.model.revision,
        use_exact_model_name=True,  # otherwise Unsloth may swap in its mirror and drop the revision
        max_seq_length=cfg.train.max_length,
        dtype=None,
        load_in_4bit=False,  # 16-bit LoRA (docs/decisions.md, base model)
        load_in_16bit=True,
        text_only=cfg.model.text_only,
        random_state=cfg.seed,
    )
    model = FastLanguageModel.get_peft_model(
        model,
        r=cfg.lora.rank,
        lora_alpha=cfg.lora.alpha,
        lora_dropout=cfg.lora.dropout,
        use_gradient_checkpointing="unsloth",
        random_state=cfg.seed,
    )
    return model, tokenizer


def same_tokenization(trainer_tokenizer: Any, hf_tokenizer: Any, row: Row) -> None:
    """The trainer's tokenizer (used for padding) must encode the rows' text to the same IDs."""
    text = hf_tokenizer.decode(row.input_ids)
    ids = trainer_tokenizer(text, add_special_tokens=False)["input_ids"]
    if list(ids) != row.input_ids:
        raise RuntimeError("the trainer's tokenizer encodes differently from the model's own")


# ----------------------------------------------------------------------------- run


def session_limit(minutes: float | None, steps: int | None) -> Any:
    """Saves and stops after `minutes` of training or `steps` steps in this session, so a free GPU
    session ends with a checkpoint instead of being cut off (`steps` is for tests)."""
    from transformers import TrainerCallback

    class SessionLimit(TrainerCallback):  # type: ignore[misc]
        def __init__(self) -> None:
            self.t0 = time.time()
            self.done = 0

        def on_step_end(self, args: Any, state: Any, control: Any, **kw: Any) -> Any:
            self.done += 1
            over_time = minutes is not None and time.time() - self.t0 > minutes * 60
            if over_time or (steps is not None and self.done >= steps):
                control.should_save = True
                control.should_training_stop = True
            return control

    return SessionLimit()


def latest_checkpoint(work_dir: Path) -> Path | None:
    ckpts = sorted(work_dir.glob("checkpoint-*"), key=lambda p: int(p.name.split("-")[1]))
    return ckpts[-1] if ckpts else None


def git_commit() -> str | None:
    """The notebook sets TOOLSMITH_COMMIT; locally, ask git."""
    if commit := os.environ.get("TOOLSMITH_COMMIT"):
        return commit
    try:
        out = subprocess.run(["git", "rev-parse", "HEAD"], capture_output=True, text=True,
                             check=True, timeout=10, cwd=ROOT)  # fmt: skip
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--config", type=Path, required=True)
    p.add_argument("--smoke", action="store_true")
    p.add_argument(
        "--work-dir", type=Path, default=None, help="checkpoints (default: checkpoints/)"
    )
    p.add_argument("--runs-dir", type=Path, default=ROOT / "results" / "runs")
    p.add_argument(
        "--session-minutes",
        type=float,
        default=None,
        help="save and stop after this much training (free GPU session limits)",
    )
    p.add_argument(
        "--session-steps",
        type=int,
        default=None,
        help="stop after this many steps (tests and speed trials)",
    )
    p.add_argument(
        "--stats-only",
        type=Path,
        default=None,
        metavar="OUT_JSON",
        help="build the rows, write their statistics here and stop (no model, CPU)",
    )
    args = p.parse_args(argv)
    cfg = load_config(args.config)
    if args.stats_only:
        _, stats = build_dataset(cfg, load_tokenizer(cfg), smoke=False)
        args.stats_only.parent.mkdir(parents=True, exist_ok=True)
        args.stats_only.write_text(json.dumps({"run_id": cfg.run_id, **stats}, indent=1) + "\n")
        print(json.dumps(stats, indent=1))
        return 0
    run_id = cfg.run_id + ("-smoke" if args.smoke else "")
    work = args.work_dir or ROOT / "checkpoints" / run_id
    out = args.runs_dir / run_id
    out.mkdir(parents=True, exist_ok=True)
    started = time.time()

    from toolsmith.probe.t4_feasibility import env_report, peak_memory_gb, reset_peak_memory

    model, trainer_tokenizer = load_model(cfg, args.smoke)  # first: Unsloth patches on import
    hf_tokenizer = load_tokenizer(cfg)
    rows, stats = build_dataset(cfg, hf_tokenizer, args.smoke)
    same_tokenization(trainer_tokenizer, hf_tokenizer, rows[0])
    print(json.dumps(stats, indent=1))

    from datasets import Dataset
    from trl import SFTConfig, SFTTrainer

    dataset = Dataset.from_list([{"input_ids": r.input_ids, "labels": r.labels} for r in rows])
    t = cfg.train
    sft_args = SFTConfig(
        output_dir=str(work),
        num_train_epochs=t.epochs,
        max_steps=cfg.smoke.max_steps if args.smoke else -1,
        per_device_train_batch_size=t.batch_size,
        gradient_accumulation_steps=t.grad_accum if not args.smoke else 1,
        learning_rate=t.learning_rate,
        lr_scheduler_type=t.lr_scheduler,
        warmup_steps=t.warmup,
        weight_decay=t.weight_decay,
        max_grad_norm=t.max_grad_norm,
        optim=t.optim,
        max_length=t.max_length,
        packing=False,
        logging_steps=1 if args.smoke else t.logging_steps,
        save_strategy="steps",
        save_steps=1 if args.smoke else t.save_steps,
        save_total_limit=t.save_total_limit,
        report_to="none",
        seed=cfg.seed,
        data_seed=cfg.seed,
        **(
            {"use_cpu": True, "fp16": False, "bf16": False}
            if args.smoke
            else {"fp16": t.precision == "fp16", "bf16": t.precision == "bf16"}
        ),
    )
    trainer = SFTTrainer(
        model=model,
        args=sft_args,
        train_dataset=dataset,
        processing_class=trainer_tokenizer,
        callbacks=[session_limit(args.session_minutes, args.session_steps)],
    )
    # The rows are already tokenized and masked; nothing in the trainer may drop or relabel them.
    prepared = trainer.train_dataset
    if (
        len(prepared) != len(rows)
        or sum(sum(1 for x in lab if x != IGNORE) for lab in prepared["labels"])
        != stats["trained_tokens"]
    ):
        raise RuntimeError("the trainer changed the rows or their loss mask")

    resume = latest_checkpoint(work)
    reset_peak_memory()
    t0 = time.time()
    trainer.train(resume_from_checkpoint=str(resume) if resume else None)
    train_seconds = time.time() - t0
    adapter = work / "adapter"
    if trainer.state.global_step >= trainer.state.max_steps:
        trainer.save_model(str(adapter))  # the final adapter, once the run is complete

    record = {
        "run_id": run_id,
        "smoke": args.smoke,
        "config": cfg.model_dump(mode="json"),
        "git_commit": git_commit(),
        "started_at": datetime.fromtimestamp(started, UTC).isoformat(),
        "resumed_from": resume.name if resume else None,
        "data": stats,
        "env": env_report().model_dump(),
        "train_seconds_this_session": round(train_seconds, 1),
        "wall_seconds_this_session": round(time.time() - started, 1),
        "peak_gpu_memory_gb": peak_memory_gb(),
        "global_step": trainer.state.global_step,
        "max_steps": trainer.state.max_steps,
        "finished": trainer.state.global_step >= trainer.state.max_steps,
        "final_loss": next(
            (h["loss"] for h in reversed(trainer.state.log_history) if "loss" in h), None
        ),
        "adapter_dir": str(adapter),
    }
    # One line per session, so a run that spans several GPU sessions keeps each one's cost.
    session_keys = ("started_at", "resumed_from", "global_step", "finished",
                    "train_seconds_this_session",
                    "wall_seconds_this_session", "peak_gpu_memory_gb", "git_commit")  # fmt: skip
    session = {k: record[k] for k in session_keys} | {"gpus": record["env"].get("gpus")}
    with (out / "sessions.jsonl").open("a", encoding="utf-8", newline="\n") as f:
        f.write(json.dumps(session) + "\n")
    (out / "config.yaml").write_text(yaml.safe_dump(cfg.model_dump(mode="json"), sort_keys=False))
    (out / "run.json").write_text(json.dumps(record, indent=1) + "\n")
    with (out / "log_history.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(h) + "\n" for h in trainer.state.log_history)
    print(json.dumps({k: record[k] for k in ("run_id", "global_step", "final_loss")}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
