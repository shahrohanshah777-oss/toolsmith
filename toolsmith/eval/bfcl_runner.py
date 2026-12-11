"""BFCL regression check: a fixed, seeded sample of BFCL's non-live categories, through `bfcl-eval`.

Runs in its **own environment** (`requirements-bfcl.txt`, Python 3.12): `bfcl-eval==2026.3.23` pins
numpy 1.26.4 (no Python 3.13 wheels) and packages that conflict with the main stack. So this
script imports nothing from `toolsmith`; run it by path:

    uv venv -p 3.12 .venv-bfcl
    uv pip install -p .venv-bfcl --torch-backend cpu -r requirements-bfcl.txt
    .venv-bfcl/Scripts/python toolsmith/eval/bfcl_runner.py --alias qwen35-2b-base \
        --model Qwen/Qwen3.5-2B --base-url http://localhost:8000/v1 --per-category 50

How: Qwen3.5 is not in bfcl-eval's model registry, so the script registers each model at runtime
with BFCL's own OpenAI function-calling handler (`OpenAICompletionsHandler`), pointed at
`--base-url`. The server parses tool calls itself (vLLM `--tool-call-parser qwen3_coder`, or Groq),
exactly as in Planner-Bench. Then it calls BFCL's own generation and AST evaluation on the sampled
IDs (`--run-ids`, `--partial-eval`) and copies the scores to `--out`.
"""

from __future__ import annotations

import argparse
import io
import json
import os
import random
import shutil
import sys
from pathlib import Path
from types import SimpleNamespace
from typing import Any

CATEGORIES = ["simple_python", "multiple", "parallel", "parallel_multiple", "irrelevance"]


def sample_ids(
    data_dir: Path, categories: list[str], per_category: int, seed: int
) -> dict[str, list[str]]:
    """Seeded sample of test IDs per category; 0 = all. Same seed -> same IDs for every model."""
    out: dict[str, list[str]] = {}
    for cat in categories:
        lines = (data_dir / f"BFCL_v4_{cat}.json").read_text(encoding="utf-8").splitlines()
        ids = sorted((json.loads(line)["id"] for line in lines if line.strip()),
                     key=lambda i: int(i.rsplit("_", 1)[1]))  # fmt: skip
        if 0 < per_category < len(ids):
            ids = sorted(random.Random(f"{seed}:{cat}").sample(ids, per_category),
                         key=lambda i: int(i.rsplit("_", 1)[1]))  # fmt: skip
        out[cat] = ids
    return out


# BFCL records *any* exception during an item as that item's answer ("Error during inference: ...")
# and scores it wrong. That is right for a model failure, such as Groq refusing a malformed tool
# call (HTTP 400 `tool_use_failed`), but not for a dropped connection or a server error, which says
# nothing about the model (for example the PC going to sleep mid-run). Those are removed before
# and after generation so the items are generated again, and scoring waits until none are left.
TRANSIENT_MARKERS = ("Connection error", "APIConnectionError", "APITimeoutError", "timed out",
                     "Error code: 5")  # fmt: skip


def is_transient_error(result: object) -> bool:
    return (
        isinstance(result, str)
        and result.startswith("Error during inference")
        and any(m in result for m in TRANSIENT_MARKERS)
    )


def drop_transient_errors(result_dir: Path) -> int:
    """Remove items whose saved answer is a transport or server error; return how many."""
    dropped = 0
    for path in result_dir.rglob("*_result.json"):
        lines = [ln for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]
        keep = [ln for ln in lines if not is_transient_error(json.loads(ln).get("result"))]
        if len(keep) != len(lines):
            dropped += len(lines) - len(keep)
            path.write_text("".join(f"{ln}\n" for ln in keep), encoding="utf-8")
    return dropped


def main(argv: list[str] | None = None) -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--alias", required=True, help="name for results, e.g. qwen35-2b-sft")
    p.add_argument("--model", required=True, help="model name as served by the endpoint")
    p.add_argument("--base-url", required=True)
    p.add_argument("--api-key-env", default=None)
    p.add_argument("--categories", default=",".join(CATEGORIES))
    p.add_argument("--per-category", type=int, default=50, help="0 = every test entry")
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--temperature", type=float, default=0.001, help="BFCL's default")
    p.add_argument("--extra-body", default="{}",
                   help="JSON merged into every request, e.g. '{\"reasoning_effort\": \"none\"}' "
                        "(the same setting Planner-Bench runs used, rule 4.5)")  # fmt: skip
    p.add_argument("--threads", type=int, default=1)
    p.add_argument("--workdir", type=Path, default=Path(".bfcl_work"))
    p.add_argument("--out", type=Path, default=None, help="default: results/bfcl/<alias>")
    args = p.parse_args(argv)

    # bfcl-eval prints emoji; a Windows console (cp1252) would crash on them.
    for stream in (sys.stdout, sys.stderr):
        if isinstance(stream, io.TextIOWrapper):
            stream.reconfigure(encoding="utf-8", errors="replace")

    # bfcl-eval reads these at import time, so set them first.
    args.workdir = args.workdir.resolve()
    args.workdir.mkdir(parents=True, exist_ok=True)
    os.environ["BFCL_PROJECT_ROOT"] = str(args.workdir)
    os.environ["OPENAI_BASE_URL"] = args.base_url
    os.environ["OPENAI_API_KEY"] = os.environ.get(args.api_key_env or "", "") or "none"

    import bfcl_eval
    import bfcl_eval.constants.model_config as mc
    from bfcl_eval._llm_response_generation import main as generation_main
    from bfcl_eval.eval_checker.eval_runner import main as evaluation_main
    from bfcl_eval.model_handler.api_inference.openai_completion import OpenAICompletionsHandler

    extra_body: dict[str, Any] = json.loads(args.extra_body)

    class Handler(OpenAICompletionsHandler):  # type: ignore[misc]
        """BFCL's own handler, plus `extra_body` on every request (passed through BFCL's retry
        wrapper to `client.chat.completions.create`)."""

        def generate_with_backoff(self, **kwargs: Any) -> Any:
            if extra_body:
                kwargs["extra_body"] = {**extra_body, **kwargs.get("extra_body", {})}
            return super().generate_with_backoff(**kwargs)

    key = f"{args.alias}-FC"
    config = mc.ModelConfig(
        model_name=args.model,
        display_name=f"{args.alias} (FC, via {args.base_url})",
        url=args.base_url,
        org="toolsmith",
        license="see model card",
        model_handler=Handler,
        is_fc_model=True,
        underscore_to_dot=True,
    )
    mc.MODEL_CONFIG_MAPPING[key] = config
    mc.api_inference_model_map[key] = config

    categories = args.categories.split(",")
    data_dir = Path(bfcl_eval.__file__).parent / "data"
    ids = sample_ids(data_dir, categories, args.per_category, args.seed)
    (args.workdir / "test_case_ids_to_generate.json").write_text(json.dumps(ids, indent=1))

    gen: dict[str, Any] = {
        "model": [key], "test_category": categories, "temperature": args.temperature,
        "include_input_log": False, "exclude_state_log": True, "num_gpus": 1,
        "num_threads": args.threads, "gpu_memory_utilization": 0.9, "backend": "vllm",
        "skip_server_setup": True, "local_model_path": None,
        "result_dir": str(args.workdir / "result"), "allow_overwrite": False, "run_ids": True,
        "enable_lora": False, "max_lora_rank": None, "lora_modules": None,
    }  # fmt: skip
    result_dir = args.workdir / "result"
    if dropped := drop_transient_errors(result_dir):
        print(f"BFCL: regenerating {dropped} items that failed with connection or server errors")
    generation_main(SimpleNamespace(**gen))
    if dropped := drop_transient_errors(result_dir):
        sys.exit(f"BFCL: {dropped} items failed with connection or server errors; rerun to retry")
    evaluation_main(
        [key], categories, str(args.workdir / "result"), str(args.workdir / "score"), True
    )

    out = args.out or Path("results") / "bfcl" / args.alias
    out.mkdir(parents=True, exist_ok=True)
    shutil.copytree(args.workdir / "score", out / "score", dirs_exist_ok=True)
    shutil.copytree(args.workdir / "result", out / "result", dirs_exist_ok=True)
    meta = {
        "alias": args.alias, "model": args.model, "base_url": args.base_url,
        "bfcl_eval_version": _version("bfcl-eval"), "categories": categories,
        "per_category": args.per_category, "seed": args.seed, "temperature": args.temperature,
        "extra_body": extra_body, "n_ids": {c: len(v) for c, v in ids.items()},
    }  # fmt: skip
    (out / "run.json").write_text(json.dumps(meta, indent=2) + "\n")
    (out / "test_ids.json").write_text(json.dumps(ids, indent=1) + "\n")
    print(f"BFCL scores -> {out / 'score'}")


def _version(pkg: str) -> str:
    from importlib.metadata import version

    return version(pkg)


if __name__ == "__main__":
    main()
