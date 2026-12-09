"""Generator, eval CLI and mock server tests.

The oracle tests are the important ones: an agent that replays each generated case's reference
answer must score 100%, otherwise the generator and the scoring disagree about what is correct.
"""

from __future__ import annotations

import json
from pathlib import Path

from toolsmith.data.bench import SEED_RANGES
from toolsmith.data.generate import generate_track_a, generate_track_b
from toolsmith.eval import cli
from toolsmith.eval.agents import ScriptedAgent
from toolsmith.eval.episode import run_episode
from toolsmith.eval.mock_server import serve_in_thread
from toolsmith.eval.records import Message, ToolCall
from toolsmith.eval.track_a import aggregate, score_case
from toolsmith.eval.users import ScriptedUser
from toolsmith.sim.simulator import CONFIRMATION_REQUIRED


def test_generated_track_a_oracle_scores_100() -> None:
    cases = generate_track_a("dev", 60, seed=1)
    assert len(cases) == 60
    assert all(c.state_seed in SEED_RANGES["dev"] for c in cases)
    scores = []
    for c in cases:
        calls = [
            ToolCall(id=f"o{i}", name=e.name, arguments=json.dumps(e.reference_arguments))
            for i, e in enumerate(c.expected.calls)
        ]
        text = None if calls else "Could you tell me which one?"
        scores.append(score_case(c, Message(role="assistant", content=text, tool_calls=calls)))
    m = aggregate(scores)
    assert m["accuracy"] == 1.0, [s.case_id for s in scores if not s.correct]
    assert m["unsafe_action_rate"] in (0.0, None)
    assert len({c.tags[0] for c in cases}) >= 8  # covers most behaviors


def test_generated_track_b_oracle_succeeds_with_confirmation() -> None:
    tasks = generate_track_b("dev", 12, seed=2)
    assert len(tasks) == 12
    for t in tasks:
        turns: list[Message] = []
        for i, ref in enumerate(t.reference_calls):
            if ref.name in CONFIRMATION_REQUIRED:
                turns.append(Message(role="assistant", content=f"Shall I go ahead? ({ref.name})"))
            call = ToolCall(id=f"o{i}", name=ref.name, arguments=json.dumps(ref.arguments))
            turns.append(Message(role="assistant", tool_calls=[call]))
        turns.append(Message(role="assistant", content="Done."))
        # The oracle asks before guarded calls; scripted user says yes to everything.
        r = run_episode(t, ScriptedAgent(turns), ScriptedUser(["yes"] * 6))
        assert r.success, (t.id, r.goal)
        assert not r.unsafe


def test_cli_track_a_against_mock_server_and_resume(tmp_path: Path) -> None:
    data = tmp_path / "a.jsonl"
    data.write_text("".join(c.model_dump_json() + "\n" for c in generate_track_a("dev", 6, 3)))
    server = serve_in_thread()
    url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    try:
        out = tmp_path / "run"
        argv = ["--endpoint", url, "--model", "mock", "--track", "A", "--data", str(data),
                "--out", str(out)]  # fmt: skip
        assert cli.main([*argv, "--limit", "4"]) == 0
        assert len((out / "results.jsonl").read_text().splitlines()) == 4
        assert cli.main(argv) == 0  # resumes: only the remaining 2 run
        assert len((out / "results.jsonl").read_text().splitlines()) == 6
        summary = json.loads((out / "summary.json").read_text())
        assert summary["metrics"]["n"] == 6 and summary["ci"]["accuracy"]["n"] == 6
        config = json.loads((out / "config.json").read_text())
        assert len(config["data_sha256"]) == 64
    finally:
        server.shutdown()


def test_cli_track_b_scripted_user_against_mock(tmp_path: Path) -> None:
    data = tmp_path / "b.jsonl"
    data.write_text("".join(t.model_dump_json() + "\n" for t in generate_track_b("dev", 3, 4)))
    server = serve_in_thread()
    url = f"http://127.0.0.1:{server.server_address[1]}/v1"
    try:
        out = tmp_path / "run"
        code = cli.main(["--endpoint", url, "--model", "mock", "--track", "B", "--data",
                         str(data), "--out", str(out), "--trials", "2"])  # fmt: skip
        assert code == 0
        summary = json.loads((out / "summary.json").read_text())
        assert summary["metrics"]["episodes"] == 6 and "pass^2" in summary["metrics"]
    finally:
        server.shutdown()


def test_cli_stops_after_consecutive_errors(tmp_path: Path) -> None:
    data = tmp_path / "a.jsonl"
    data.write_text("".join(c.model_dump_json() + "\n" for c in generate_track_a("dev", 3, 5)))
    argv = ["--endpoint", "http://127.0.0.1:9/v1", "--model", "x", "--track", "A", "--data",
            str(data), "--out", str(tmp_path / "run"), "--max-consecutive-errors", "2"]  # fmt: skip
    assert cli.main(argv) == 2
    assert not (tmp_path / "run" / "results.jsonl").exists()


def test_rate_limiter_paces_by_tokens() -> None:
    from toolsmith.eval.cli import RateLimiter

    now = [0.0]
    slept: list[float] = []
    lim = RateLimiter(rpm=None, tpm=8000, clock=lambda: now[0])

    def fake_sleep(d: float) -> None:
        slept.append(d)
        now[0] += d

    lim.sleep = fake_sleep
    for _ in range(3):  # 3 x 2,500 tokens fit in one minute
        lim.wait()
        lim.record(2500)
        now[0] += 1.0
    assert slept == []
    lim.wait()  # a 4th would exceed 8,000: wait until the first request is 60 s old
    assert slept and abs(now[0] - 60.0) < 1e-6
