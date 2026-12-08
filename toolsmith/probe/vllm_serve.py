"""Check that vLLM serves a candidate on a T4 with native tool calling, and measure throughput.

    python -m toolsmith.probe.vllm_serve --model Qwen/Qwen3.5-2B

Starts `vllm serve` as a subprocess (fp16, the model's tool-call parser), waits for /health, then:

1. tool-call check: a few prompts that need `create_event`; counts responses whose structured
   `tool_calls` the server parsed into a known tool;
2. load check: N requests at fixed concurrency; reports completion tokens/s and latency.

HTTP uses the standard library only. vLLM is only needed in the Kaggle session, never locally.
"""

from __future__ import annotations

import argparse
import json
import random
import shutil
import statistics
import subprocess
import sys
import time
import traceback
import urllib.error
import urllib.request
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from typing import Any

from toolsmith.probe.fixtures import TOOL_NAMES, TOOLS, make_conversation
from toolsmith.probe.records import StageResult, write_json
from toolsmith.probe.t4_feasibility import load_config, package_versions, peak_memory_gb


def _post(url: str, payload: dict[str, Any], timeout: float = 300.0) -> dict[str, Any]:
    req = urllib.request.Request(
        url, data=json.dumps(payload).encode(), headers={"Content-Type": "application/json"}
    )
    with urllib.request.urlopen(req, timeout=timeout) as resp:
        body: dict[str, Any] = json.loads(resp.read())
        return body


def wait_healthy(base: str, proc: subprocess.Popen[bytes], timeout_s: float) -> float:
    start = time.perf_counter()
    while time.perf_counter() - start < timeout_s:
        if proc.poll() is not None:
            raise RuntimeError(f"vllm serve exited with code {proc.returncode}")
        try:
            with urllib.request.urlopen(f"{base}/health", timeout=5) as resp:
                if resp.status == 200:
                    return time.perf_counter() - start
        except (urllib.error.URLError, ConnectionError, TimeoutError):
            pass
        time.sleep(5)
    raise TimeoutError(f"server not healthy after {timeout_s:.0f}s")


def supported_flags() -> str:
    """`vllm serve --help` text, used to skip flags this vLLM version doesn't have."""
    exe = shutil.which("vllm") or "vllm"
    out = subprocess.run([exe, "serve", "--help=all"], capture_output=True, text=True, timeout=300)
    return out.stdout + out.stderr


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(description="vLLM tool-calling and throughput probe.")
    parser.add_argument("--model", required=True)
    parser.add_argument("--config", type=Path, default=Path("configs/probe/t4_feasibility.yaml"))
    parser.add_argument("--out", type=Path, default=Path("results/phase0/t4_probe"))
    parser.add_argument("--port", type=int, default=8011)
    args = parser.parse_args(argv)

    cfg = load_config(args.config)
    m, s = cfg.models[args.model], cfg.serve
    out_dir = args.out / args.model.replace("/", "__")
    out_dir.mkdir(parents=True, exist_ok=True)
    result = StageResult(
        model=args.model,
        stage="serve",
        backend="vllm",
        smoke=False,
        ok=False,
        config=s.model_dump() | {"tool_call_parser": m.tool_call_parser},
    )
    result.extra["packages"] = package_versions()

    help_text = supported_flags()
    cmd = [
        "vllm",
        "serve",
        args.model,
        "--dtype",
        "half",
        "--port",
        str(args.port),
        "--max-model-len",
        str(s.max_model_len),
        "--gpu-memory-utilization",
        str(s.gpu_memory_utilization),
        "--enable-auto-tool-choice",
        "--tool-call-parser",
        m.tool_call_parser,
        "--seed",
        str(cfg.seed),
    ]
    if m.language_model_only:
        if "--language-model-only" in help_text:
            cmd.append("--language-model-only")
        else:
            result.extra["skipped_flag"] = "--language-model-only (not in this vLLM's --help)"
    result.extra["command"] = " ".join(cmd)

    log_path = out_dir / "serve_vllm.log"
    base = f"http://127.0.0.1:{args.port}"
    with log_path.open("wb") as log:
        proc = subprocess.Popen(cmd, stdout=log, stderr=subprocess.STDOUT)
        try:
            result.extra["startup_seconds"] = round(wait_healthy(base, proc, 1200), 1)
            url = f"{base}/v1/chat/completions"
            rng = random.Random(cfg.seed)

            def request(max_tokens: int, temperature: float) -> dict[str, Any]:
                payload = {
                    "model": args.model,
                    "messages": make_conversation(rng, 1)[:2],
                    "tools": TOOLS,
                    "max_tokens": max_tokens,
                    "temperature": temperature,
                    "chat_template_kwargs": {"enable_thinking": False},
                }
                t0 = time.perf_counter()
                body = _post(url, payload)
                body["_latency"] = time.perf_counter() - t0
                return body

            checks = []
            for _ in range(s.n_tool_checks):
                body = request(s.max_tokens, 0.0)
                msg = body["choices"][0]["message"]
                names = [c["function"]["name"] for c in (msg.get("tool_calls") or [])]
                checks.append(
                    {
                        "tool_calls": names,
                        "content": (msg.get("content") or "")[:300],
                        "finish_reason": body["choices"][0]["finish_reason"],
                    }
                )
            parsed_ok = sum(
                bool(c["tool_calls"]) and set(c["tool_calls"]) <= TOOL_NAMES for c in checks
            )
            result.extra["tool_checks"] = checks
            result.extra["tool_calls_parsed"] = f"{parsed_ok}/{s.n_tool_checks}"

            t0 = time.perf_counter()
            with ThreadPoolExecutor(max_workers=s.concurrency) as pool:
                bodies = list(
                    pool.map(lambda _: request(s.max_tokens, 1.0), range(s.n_load_requests))
                )
            wall = time.perf_counter() - t0
            completion_tokens = sum(b["usage"]["completion_tokens"] for b in bodies)
            latencies = sorted(b["_latency"] for b in bodies)
            result.tokens_per_second = round(completion_tokens / wall, 1)
            result.extra["load"] = {
                "requests": s.n_load_requests,
                "concurrency": s.concurrency,
                "wall_seconds": round(wall, 2),
                "completion_tokens": completion_tokens,
                "requests_per_second": round(s.n_load_requests / wall, 2),
                "latency_p50_s": round(statistics.median(latencies), 3),
                "latency_p95_s": round(latencies[int(0.95 * (len(latencies) - 1))], 3),
            }
            result.ok = parsed_ok > 0
        except Exception as exc:
            result.error = f"{type(exc).__name__}: {exc}\n{traceback.format_exc()[-3000:]}"
        finally:
            proc.terminate()
            try:
                proc.wait(timeout=60)
            except subprocess.TimeoutExpired:
                proc.kill()
    result.peak_gpu_memory_gb = peak_memory_gb()  # this process only; see the log for vLLM's
    write_json(result, out_dir / "serve.json")
    print(
        f"[{'OK' if result.ok else 'FAILED'}] {args.model} serve: "
        f"tool calls {result.extra.get('tool_calls_parsed')}, "
        f"{result.tokens_per_second} tok/s -> {out_dir / 'serve.json'}"
    )
    return 0 if result.ok else 1


if __name__ == "__main__":
    sys.exit(main())
