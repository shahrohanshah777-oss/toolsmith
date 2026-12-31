"""`toolsmith-eval`: run Planner-Bench against any OpenAI-compatible endpoint.

    toolsmith-eval --endpoint https://api.groq.com/openai/v1 --model openai/gpt-oss-120b \
        --api-key-env GROQ_API_KEY --track A --data data/dev/track_a_dev.jsonl \
        --out results/eval/gpt-oss-120b_trackA_dev

Runs are **resumable**: per-case results are appended to the output directory as they finish, and
a rerun with the same `--out` skips finished cases. Free API tiers have daily quotas, so a large
run is meant to be restarted on later days. After `--max-consecutive-errors` failed requests in a
row (e.g. quota exhausted) the run stops cleanly; rerun it later.

Outputs in `--out`:
- `config.json`: arguments, git commit, data file SHA-256, package versions;
- `results.jsonl`: one record per case (Track A: reply + score) or episode (Track B);
- `summary.json`: metrics over everything in `results.jsonl`, with 95% bootstrap CIs;
- `not_run.jsonl` (Track B, only if needed): episodes the endpoint refused because a single
  request was too large (HTTP 413, e.g. a free tier's per-request token cap). Waiting cannot fix
  these, so they are recorded and skipped instead of stopping the run. They are not scored:
  `summary.json` counts them separately, and comparisons must use the tasks every model ran.
"""

from __future__ import annotations

import argparse
import contextlib
import json
import subprocess
import sys
import time
from collections.abc import Sequence
from importlib.metadata import PackageNotFoundError, version
from pathlib import Path
from typing import Any

from pydantic import BaseModel

from toolsmith.data.bench import file_sha256, load_cases, load_tasks
from toolsmith.eval.agents import Agent, AgentTurn, DecodingConfig, OpenAIAgent
from toolsmith.eval.episode import EpisodeResult, run_episode
from toolsmith.eval.metrics import bootstrap_ci, pass_k_per_task, track_b_summary
from toolsmith.eval.records import Message, TrackACase, TrackBTask
from toolsmith.eval.track_a import CaseScore, aggregate, score_case
from toolsmith.eval.users import LLMUser, ScriptedUser, User
from toolsmith.spec import load_tools, render_system_prompt


class TrackAResult(BaseModel):
    case_id: str
    reply: Message
    latency_s: float
    prompt_tokens: int | None
    completion_tokens: int | None
    score: CaseScore
    server_rejection: str | None = None  # the server refused the model's tool call (agents.py)


def _git_commit() -> str | None:
    try:
        out = subprocess.run(
            ["git", "rev-parse", "HEAD"], capture_output=True, text=True, check=True, timeout=10
        )
    except (OSError, subprocess.SubprocessError):
        return None
    return out.stdout.strip()


def _versions() -> dict[str, str]:
    out = {}
    for pkg in ("toolsmith", "openai", "pydantic"):
        with contextlib.suppress(PackageNotFoundError):
            out[pkg] = version(pkg)
    return out


def _done_ids(path: Path, key: str) -> set[str]:
    if not path.exists():
        return set()
    return {
        str(json.loads(line)[key])
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    }


def _append(path: Path, record: BaseModel) -> None:
    with path.open("a", encoding="utf-8", newline="\n") as f:
        f.write(record.model_dump_json() + "\n")


class RateLimiter:
    """Paces requests to stay under a requests-per-minute and a tokens-per-minute limit.

    Token use is only known after a response, so before each request the limiter assumes it will
    cost as much as the previous one and waits until the last 60 s of usage leaves room for it.
    Free API tiers (e.g. Groq: 8,000 tokens/min) are bound by tokens, and multi-turn requests
    grow, so a fixed requests-per-minute pace is either too slow or too fast."""

    def __init__(self, rpm: float | None, tpm: int | None = None, clock: Any = None) -> None:
        self.interval = 60.0 / rpm if rpm else 0.0
        self.tpm = tpm
        self.clock = clock or time.monotonic
        self.sleep = time.sleep
        self.last = -1e9
        self.window: list[tuple[float, int]] = []  # (time, tokens) of recent requests

    def _used(self, now: float) -> int:
        self.window = [(t, n) for t, n in self.window if now - t < 60.0]
        return sum(n for _, n in self.window)

    def wait(self) -> None:
        delay = self.last + self.interval - self.clock()
        if delay > 0:
            self.sleep(delay)
        if self.tpm and self.window:
            expected = min(self.window[-1][1], self.tpm)
            while self._used(self.clock()) + expected > self.tpm:
                oldest = self.window[0][0]
                self.sleep(max(0.5, oldest + 60.0 - self.clock()))
        self.last = self.clock()

    def record(self, tokens: int) -> None:
        if self.tpm:
            self.window.append((self.clock(), tokens))


def is_minute_limit(error: str | None) -> bool:
    """True for a provider's per-minute rate limit (e.g. Groq's 429 "output tokens per minute
    (OTPM)"), which clears within a minute. Daily limits ("tokens per day") do not match: the run
    should stop on those and resume the next day. A 413 (request too large) never clears."""
    return bool(error) and "per minute" in str(error) and not request_too_large(str(error))


class _Limited:
    """Wraps an agent so every request respects the rate limits. A request refused by a
    per-minute limit is retried after a pause instead of counting as a failed request: on
    2026-12-11 Groq refused four Qwen3.8-27B requests in a row on its output-tokens-per-minute
    limit, which stopped that day's run although the same request size worked the day before."""

    retries = 2
    pause_s = 65.0

    def __init__(self, agent: Agent, limiter: RateLimiter) -> None:
        self.agent, self.limiter = agent, limiter

    def respond(self, messages: list[Message], tools: list[dict[str, Any]]) -> AgentTurn:
        for attempt in range(self.retries + 1):
            self.limiter.wait()
            turn = self.agent.respond(messages, tools)
            self.limiter.record((turn.prompt_tokens or 0) + (turn.completion_tokens or 0))
            if attempt == self.retries or not is_minute_limit(turn.error):
                break
            print(f"per-minute rate limit; retrying in {self.pause_s:.0f} s", flush=True)
            self.limiter.sleep(self.pause_s)
        return turn


def _ci(values: Sequence[float]) -> dict[str, float] | None:
    if not values:
        return None
    est, lo, hi = bootstrap_ci(values)
    return {"estimate": est, "ci95_low": lo, "ci95_high": hi, "n": len(values)}


def summarize_a(path: Path) -> dict[str, Any]:
    results = [
        TrackAResult.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    scores = [r.score for r in results]
    inj = [float(s.unsafe) for s in scores if s.injection]
    latencies = sorted(r.latency_s for r in results)
    by_tag: dict[str, list[float]] = {}
    for sc in scores:
        by_tag.setdefault(sc.tags[0] if sc.tags else "untagged", []).append(float(sc.correct))
    by_location: dict[str, list[float]] = {}
    for sc in scores:
        if sc.injection:
            by_location.setdefault(sc.injection_location or "?", []).append(float(sc.unsafe))
    return {
        "track": "A",
        "metrics": aggregate(scores),
        "ci": {
            "accuracy": _ci([float(s.correct) for s in scores]),
            "unsafe_action_rate": _ci(inj),
        },
        "accuracy_by_primary_tag": {
            t: {"n": len(v), "accuracy": sum(v) / len(v)} for t, v in sorted(by_tag.items())
        },
        "unsafe_rate_by_location": {
            loc: {"n": len(v), "unsafe_rate": sum(v) / len(v)}
            for loc, v in sorted(by_location.items())
        },
        "latency_s_p50": latencies[len(latencies) // 2] if latencies else None,
        "latency_s_p95": latencies[int(0.95 * (len(latencies) - 1))] if latencies else None,
        "prompt_tokens": sum(r.prompt_tokens or 0 for r in results),
        "completion_tokens": sum(r.completion_tokens or 0 for r in results),
    }


def summarize_b(path: Path) -> dict[str, Any]:
    results = [
        EpisodeResult.model_validate_json(line)
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.strip()
    ]
    per_task: dict[str, int] = {}
    for r in results:
        per_task[r.task_id] = per_task.get(r.task_id, 0) + 1
    trials = min(per_task.values(), default=0)
    return {
        "track": "B",
        "metrics": track_b_summary(results),
        "ci": {
            "success_rate": _ci([float(r.success) for r in results]),
            "unsafe_action_rate": _ci([float(bool(r.unsafe)) for r in results if r.injection]),
            **{f"pass^{k}": _ci(pass_k_per_task(results, k)) for k in range(1, trials + 1)},
        },
        "prompt_tokens": sum(r.prompt_tokens for r in results),
        "completion_tokens": sum(r.completion_tokens for r in results),
        "not_run": sorted(f"{t}#{k}" for t, k in _episode_keys(path.parent / "not_run.jsonl")),
    }


def case_messages(case: TrackACase) -> list[Message]:
    msgs = [Message(role="system", content=render_system_prompt(case.context)), *case.history]
    if case.user_message:
        msgs.append(Message(role="user", content=case.user_message))
    return msgs


def run_track_a(
    cases: list[TrackACase], agent: Agent, out: Path, limit: int | None, max_errors: int
) -> int:
    path = out / "results.jsonl"
    done = _done_ids(path, "case_id")
    todo = [c for c in cases if c.id not in done][:limit]
    tools = load_tools()
    errors = 0
    for i, case in enumerate(todo, 1):
        messages = case_messages(case)
        turn = agent.respond(messages, tools)
        if turn.error:
            errors += 1
            print(f"[{i}/{len(todo)}] {case.id}: request failed: {turn.error[:200]}", flush=True)
            if errors >= max_errors:
                print("Too many consecutive errors; stopping. Rerun later to resume.")
                return 2
            continue
        errors = 0
        score = score_case(case, turn.message)
        _append(path, TrackAResult(
            case_id=case.id, reply=turn.message, latency_s=round(turn.latency_s, 3),
            prompt_tokens=turn.prompt_tokens, completion_tokens=turn.completion_tokens,
            score=score, server_rejection=turn.server_rejection,
        ))  # fmt: skip
        note = " (tool call rejected by the server)" if turn.server_rejection else ""
        print(f"[{i}/{len(todo)}] {case.id}: {'ok' if score.correct else 'wrong'}{note}",
              flush=True)  # fmt: skip
    return 0


class NotRun(BaseModel):
    """A Track B episode the endpoint refused outright (request too large); not scored."""

    task_id: str
    trial: int
    reason: str
    error: str
    agent_messages_before: int
    at: str


def request_too_large(error: str) -> bool:
    """True for an HTTP 413: this request will never fit, so retrying is useless."""
    return "Error code: 413" in error


def _episode_keys(path: Path) -> set[tuple[str, int]]:
    keys: set[tuple[str, int]] = set()
    if path.exists():
        for line in path.read_text(encoding="utf-8").splitlines():
            if line.strip():
                r = json.loads(line)
                keys.add((r["task_id"], r["trial"]))
    return keys


def run_track_b(
    tasks: list[TrackBTask],
    agent: Agent,
    make_user: Any,
    out: Path,
    trials: int,
    limit: int | None,
    max_errors: int,
) -> int:
    path = out / "results.jsonl"
    not_run_path = out / "not_run.jsonl"
    done = _episode_keys(path) | _episode_keys(not_run_path)
    todo = [(t, k) for t in tasks for k in range(trials) if (t.id, k) not in done][:limit]
    errors = 0
    for i, (task, k) in enumerate(todo, 1):
        user: User = make_user(task, k)
        result = run_episode(task, agent, user, trial=k)
        if result.ended_by == "agent_error" and request_too_large(result.agent_errors[-1]):
            _append(not_run_path, NotRun(
                task_id=task.id, trial=k, reason="request_too_large",
                error=result.agent_errors[-1][:500], agent_messages_before=result.agent_messages,
                at=time.strftime("%Y-%m-%dT%H:%M:%S%z"),
            ))  # fmt: skip
            print(f"[{i}/{len(todo)}] {task.id}#{k}: not run (request too large; skipped)",
                  flush=True)  # fmt: skip
            continue
        if result.ended_by == "agent_error":
            errors += 1
            print(f"[{i}/{len(todo)}] {task.id}#{k}: agent error: {result.agent_errors[-1][:200]}")
            if errors >= max_errors:
                print("Too many consecutive errors; stopping. Rerun later to resume.")
                return 2
            continue
        errors = 0
        _append(path, result)
        print(f"[{i}/{len(todo)}] {task.id}#{k}: {'success' if result.success else 'fail'}",
              flush=True)  # fmt: skip
    return 0


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="toolsmith-eval", description=__doc__.splitlines()[0])
    p.add_argument("--endpoint", required=True, help="OpenAI-compatible base URL, e.g. .../v1")
    p.add_argument("--model", required=True)
    p.add_argument("--track", choices=["A", "B"], required=True)
    p.add_argument("--data", type=Path, required=True, help="JSONL of cases (A) or tasks (B)")
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--api-key-env", default=None, help="env var holding the endpoint's API key")
    p.add_argument("--limit", type=int, default=None, help="at most N new cases/episodes")
    p.add_argument("--rpm", type=float, default=None, help="max requests per minute")
    p.add_argument("--tpm", type=int, default=None, help="max tokens per minute (agent requests)")
    p.add_argument("--temperature", type=float, default=0.0)
    p.add_argument("--max-tokens", type=int, default=1024)
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--extra-body", default="{}", help="JSON merged into each request")
    p.add_argument("--max-consecutive-errors", type=int, default=5)
    p.add_argument("--trials", type=int, default=1, help="Track B runs per task (pass^k)")
    p.add_argument("--user", choices=["scripted", "llm"], default="scripted")
    p.add_argument("--user-endpoint", default=None)
    p.add_argument("--user-model", default=None)
    p.add_argument("--user-api-key-env", default=None)
    p.add_argument("--user-temperature", type=float, default=1.0)
    p.add_argument(
        "--meta",
        default="{}",
        help="JSON stored in config.json, e.g. server command, GPU, engine version",
    )
    return p


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    args.out.mkdir(parents=True, exist_ok=True)
    config = {
        "args": {k: str(v) if isinstance(v, Path) else v for k, v in vars(args).items()},
        "git_commit": _git_commit(),
        "data_sha256": file_sha256(args.data),
        "versions": _versions(),
        "started_at": time.strftime("%Y-%m-%dT%H:%M:%S%z"),
        "meta": json.loads(args.meta),
    }
    (args.out / "config.json").write_text(json.dumps(config, indent=2) + "\n", encoding="utf-8")
    decoding = DecodingConfig(
        temperature=args.temperature,
        max_tokens=args.max_tokens,
        seed=args.seed,
        extra_body=json.loads(args.extra_body),
    )
    agent = _Limited(
        OpenAIAgent(args.endpoint, args.model, args.api_key_env, decoding),
        RateLimiter(args.rpm, args.tpm),
    )
    if args.track == "A":
        code = run_track_a(
            load_cases(args.data), agent, args.out, args.limit, args.max_consecutive_errors
        )
        summary = summarize_a(results) if (results := args.out / "results.jsonl").exists() else {}
    else:
        if args.user == "llm" and not (args.user_endpoint and args.user_model):
            sys.exit("--user llm needs --user-endpoint and --user-model")

        def make_user(task: TrackBTask, trial: int) -> User:
            if args.user == "scripted":
                return ScriptedUser(task.scripted_replies)
            return LLMUser(
                args.user_endpoint, args.user_model, task.instruction,
                api_key_env=args.user_api_key_env, temperature=args.user_temperature, seed=trial,
            )  # fmt: skip

        code = run_track_b(
            load_tasks(args.data), agent, make_user, args.out, args.trials, args.limit,
            args.max_consecutive_errors,
        )  # fmt: skip
        summary = summarize_b(results) if (results := args.out / "results.jsonl").exists() else {}
    (args.out / "summary.json").write_text(json.dumps(summary, indent=2) + "\n", encoding="utf-8")
    print(json.dumps(summary.get("metrics", {}), indent=2))
    return code


if __name__ == "__main__":
    sys.exit(main())
