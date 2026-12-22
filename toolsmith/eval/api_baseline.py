"""Daily runner for an API-served baseline (Phase 3 large model on Groq's free tier).

    python -m toolsmith.eval.api_baseline --alias gpt-oss-120b --model openai/gpt-oss-120b

Run it once a day until it reports everything done. Each run resumes where the last one stopped
(`toolsmith-eval` skips finished cases) and stops cleanly when the day's quota is used up. Order,
most important first:

1. Track A test (160, run once)   2. BFCL sample (250)   3. Track A dev (200)
4. Track B test (50 x 4 trials)   5. Track B dev (40)     6. Track B dev, scripted user

Track B uses the pinned simulated user on the local CPU (`toolsmith/eval/user_server.py`); this
script starts it if needed and stops it afterwards. The API key is read from `.env` (gitignored).
Each invocation appends what it used to `results/baselines/<alias>/api_usage.jsonl`.
"""

from __future__ import annotations

import argparse
import json
import os
import socket
import subprocess
import sys
import time
import urllib.request
from datetime import datetime
from pathlib import Path

from toolsmith.eval import cli

ROOT = Path(__file__).resolve().parents[2]
USER_PORT = 8081
USER_MODEL = "qwen3-4b-instruct-2507"


def load_dotenv(path: Path) -> None:
    """Minimal .env reader (KEY=VALUE lines). `.env` is this project's secret store (CLAUDE.md
    rule 3.10), so it wins over a same-named variable already in the environment; a stale
    system-wide key would otherwise be used silently. Differences are reported, never values."""
    if not path.exists():
        return
    for line in path.read_text(encoding="utf-8").splitlines():
        if "=" in line and not line.lstrip().startswith("#"):
            key, value = line.split("=", 1)
            key, value = key.strip(), value.strip().strip('"').strip("'")
            if os.environ.get(key) not in (None, value):
                print(f"note: {key} in .env differs from the environment; using .env")
            os.environ[key] = value


def _usage(results: Path) -> tuple[int, int, int]:
    """(records, prompt tokens, completion tokens) in a results.jsonl so far."""
    if not results.exists():
        return 0, 0, 0
    n = p = c = 0
    for line in results.read_text(encoding="utf-8").splitlines():
        if line.strip():
            r = json.loads(line)
            n += 1
            p += r.get("prompt_tokens") or 0
            c += r.get("completion_tokens") or 0
    return n, p, c


def _port_open(port: int) -> bool:
    with socket.socket() as s:
        s.settimeout(1)
        return s.connect_ex(("127.0.0.1", port)) == 0


def serves_user_model(port: int) -> bool:
    """True only if the server on `port` lists the simulated user's model. Any other answer,
    including an error status from an unrelated program, is False."""
    try:
        with urllib.request.urlopen(f"http://127.0.0.1:{port}/v1/models", timeout=2) as r:
            ids = [m.get("id") for m in json.load(r).get("data", [])]
    except (OSError, ValueError):
        return False
    return USER_MODEL in ids


def pick_user_port() -> int:
    """8081 unless another program holds it, then the first free port from 8091. On 2026-12-22 a
    WSL service took 8081 and answered 401; the old check only asked whether the port was open,
    so the day's Track B episodes were sent to that service and the run stopped."""
    ports: list[int] = [USER_PORT, *range(8091, 8100)]
    for port in ports:
        if serves_user_model(port) or not _port_open(port):
            return port
    raise RuntimeError("no free port for the simulated user (8081, 8091-8099)")


def start_user_server(python: Path, port: int) -> subprocess.Popen[bytes] | None:
    """Start the CPU simulated user on `port`, unless it already serves the user model there."""
    if serves_user_model(port):
        return None
    if _port_open(port):
        raise RuntimeError(f"port {port} is used by another program")
    log = (ROOT / "models" / "user_server.log").open("w")
    proc = subprocess.Popen(
        [str(python), str(ROOT / "toolsmith/eval/user_server.py"), "serve", "--device", "cpu",
         "--port", str(port), "--models-dir", str(ROOT / "models")],
        stdout=log, stderr=subprocess.STDOUT, cwd=ROOT,
    )  # fmt: skip
    for _ in range(180):
        if serves_user_model(port):
            return proc
        if proc.poll() is not None:
            raise RuntimeError("user server exited; see models/user_server.log")
        time.sleep(2)
    raise RuntimeError("user server did not start in 6 minutes")


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--alias", required=True)
    p.add_argument("--model", required=True)
    p.add_argument("--endpoint", default="https://api.groq.com/openai/v1")
    p.add_argument("--api-key-env", default="GROQ_API_KEY")
    p.add_argument("--tpm", type=int, default=7000, help="tokens/min to stay under (Groq: 8,000)")
    p.add_argument("--extra-body", default="{}")
    p.add_argument("--user-python", type=Path, default=ROOT / ".venv-user/Scripts/python.exe")
    p.add_argument("--bfcl-python", type=Path, default=ROOT / ".venv-bfcl/Scripts/python.exe")
    p.add_argument("--only", nargs="*", help="run only these stages")
    args = p.parse_args(argv)
    load_dotenv(ROOT / ".env")
    if not os.environ.get(args.api_key_env):
        sys.exit(f"{args.api_key_env} is not set (add it to .env)")

    out = ROOT / "results" / "baselines" / args.alias
    meta = json.dumps({"platform": "local PC + API", "endpoint": args.endpoint,
                       "user_model": "unsloth/Qwen3-4B-Instruct-2507-GGUF Q4_K_M (pinned), "
                                     "llama.cpp CPU"})  # fmt: skip
    base = ["--endpoint", args.endpoint, "--model", args.model, "--api-key-env", args.api_key_env,
            "--tpm", str(args.tpm), "--extra-body", args.extra_body, "--meta", meta,
            "--max-consecutive-errors", "3"]  # fmt: skip
    user_port = pick_user_port()
    user = ["--user", "llm", "--user-endpoint", f"http://127.0.0.1:{user_port}/v1",
            "--user-model", USER_MODEL, "--user-temperature", "1.0"]  # fmt: skip
    data = ROOT / "data"
    # Test sets first: Phase 5 waits for both Groq baselines on the test sets (Rohan,
    # 2026-12-10), so the dev runs come after them (Rohan, 2026-12-12).
    stages: list[tuple[str, list[str]]] = [
        ("trackA_test", ["--track", "A", "--data", str(data / "bench/track_a_test.jsonl")]),
        ("bfcl", []),
        ("trackB_test", ["--track", "B", "--data", str(data / "bench/track_b_test.jsonl"),
                         *user, "--trials", "4"]),
        ("trackA_dev", ["--track", "A", "--data", str(data / "dev/track_a_dev.jsonl")]),
        ("trackB_dev", ["--track", "B", "--data", str(data / "dev/track_b_dev.jsonl"),
                        *user, "--trials", "1"]),
        ("trackB_dev_scripted", ["--track", "B", "--data", str(data / "dev/track_b_dev.jsonl"),
                                 "--user", "scripted", "--trials", "1"]),
    ]  # fmt: skip
    expected = {"trackA_test": 160, "trackA_dev": 200, "trackB_test": 200, "trackB_dev": 40,
                "trackB_dev_scripted": 40}  # fmt: skip
    user_proc = None
    log = out / "api_usage.jsonl"
    out.mkdir(parents=True, exist_ok=True)
    try:
        for name, extra in stages:
            if args.only and name not in args.only:
                continue
            if name == "bfcl":
                if (out / "bfcl" / "run.json").exists():
                    continue
                # `-X utf8`: bfcl-eval opens its score files without an encoding, so on Windows
                # (cp1252) scoring crashed on a non-ASCII model reply (2026-12-11).
                bfcl_cmd = [
                    str(args.bfcl_python), "-X", "utf8",
                    str(ROOT / "toolsmith/eval/bfcl_runner.py"),
                    "--alias", args.alias, "--model", args.model, "--base-url", args.endpoint,
                    "--api-key-env", args.api_key_env, "--per-category", "50",
                    "--extra-body", args.extra_body,
                    "--workdir", str(ROOT / ".bfcl_work" / args.alias), "--out", str(out / "bfcl"),
                ]  # fmt: skip
                # BFCL retries rate-limit errors with backoff; once the daily quota is gone it
                # would keep retrying, so cap it. Finished items are kept and skipped next time.
                try:
                    code = subprocess.call(bfcl_cmd, cwd=ROOT, timeout=4 * 3600)
                except subprocess.TimeoutExpired:
                    code = 124
                if code != 0:
                    print("BFCL stopped (daily quota?); rerun later to resume.")
                    return 2
                continue
            results = out / name / "results.jsonl"
            before = _usage(results)
            if before[0] >= expected[name]:
                continue
            if "--user" in extra and "llm" in extra and user_proc is None:
                user_proc = start_user_server(args.user_python, user_port)
            code = cli.main([*base, *extra, "--out", str(out / name)])
            after = _usage(results)
            with log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "at": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "stage": name, "model": args.model, "new_records": after[0] - before[0],
                    "prompt_tokens": after[1] - before[1],
                    "completion_tokens": after[2] - before[2],
                }) + "\n")  # fmt: skip
            if code != 0:
                print(f"{name}: stopped after repeated errors (daily quota?). Rerun tomorrow.")
                return 2
        print("All stages done.")
        return 0
    finally:
        if user_proc is not None:
            user_proc.terminate()


if __name__ == "__main__":
    sys.exit(main())
