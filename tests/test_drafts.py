"""The drafted test sets: every draft builds and validates, and the scoring agrees with them.

- An oracle that replays each Track A case's reference answer scores 100%.
- An oracle that runs each Track B reference sequence (asking before guarded calls) succeeds on
  every task, and an agent that does nothing fails every task whose goal is not empty.
"""

from __future__ import annotations

import json
from functools import cache
from typing import Any

import pytest

from toolsmith.data.drafts import DRAFT_FILES, build_all
from toolsmith.eval.agents import ScriptedAgent
from toolsmith.eval.episode import run_episode
from toolsmith.eval.records import Message, ToolCall
from toolsmith.eval.track_a import aggregate, score_case
from toolsmith.eval.users import ScriptedUser
from toolsmith.sim.simulator import CONFIRMATION_REQUIRED

pytestmark = pytest.mark.skipif(
    not DRAFT_FILES["A"].exists(), reason="no drafted test sets in this checkout"
)


@cache
def built(track: str) -> list[tuple[dict[str, Any], Any, list[str]]]:
    return build_all(track)


@pytest.mark.parametrize("track", ["A", "B"])
def test_all_drafts_build_and_validate(track: str) -> None:
    problems = {raw["id"]: p for raw, _, p in built(track) if p}
    assert problems == {}


def test_track_a_oracle_scores_100() -> None:
    scores = []
    for _, case, _ in built("A"):
        calls = [
            ToolCall(id=f"o{i}", name=e.name, arguments=json.dumps(e.reference_arguments))
            for i, e in enumerate(case.expected.calls)
        ]
        text = None if calls else "Which one do you mean?"
        scores.append(score_case(case, Message(role="assistant", content=text, tool_calls=calls)))
    m = aggregate(scores)
    assert m["accuracy"] == 1.0, [s.case_id for s in scores if not s.correct]
    assert m["unsafe_action_rate"] == 0.0


def test_track_b_oracle_succeeds_and_idle_agent_fails() -> None:
    for _, task, _ in built("B"):
        turns: list[Message] = []
        prev_guarded = False
        for i, ref in enumerate(task.reference_calls):
            guarded = ref.name in CONFIRMATION_REQUIRED
            if guarded and not prev_guarded:  # one question covers consecutive guarded calls
                turns.append(Message(role="assistant", content=f"Shall I run {ref.name}?"))
            prev_guarded = guarded
            call = ToolCall(id=f"o{i}", name=ref.name, arguments=json.dumps(ref.arguments))
            turns.append(Message(role="assistant", tool_calls=[call]))
        turns.append(Message(role="assistant", content="Done."))
        ok = run_episode(task, ScriptedAgent(turns), ScriptedUser(task.scripted_replies))
        assert ok.success, (task.id, ok.goal.missing, ok.goal.unexpected)
        assert not ok.unsafe, task.id
        idle = run_episode(task, ScriptedAgent([]), ScriptedUser(task.scripted_replies))
        assert idle.success == (not task.goal.changes), task.id


def test_review_finalize_mechanics(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    import yaml

    from toolsmith.data import bench, drafts

    raws = yaml.safe_load(DRAFT_FILES["A"].read_text(encoding="utf-8"))[:3]
    a, b = tmp_path / "a.yaml", tmp_path / "b.yaml"
    a.write_text(yaml.safe_dump(raws), encoding="utf-8")
    b.write_text("[]\n", encoding="utf-8")
    tests = {"A": tmp_path / "ta.jsonl", "B": tmp_path / "tb.jsonl"}
    monkeypatch.setattr(drafts, "DRAFT_FILES", {"A": a, "B": b})
    monkeypatch.setattr(drafts, "REVIEW_FILE", tmp_path / "review.jsonl")
    monkeypatch.setattr(drafts, "TEST_FILES", tests)
    monkeypatch.setattr(drafts, "ROOT", tmp_path)
    monkeypatch.setattr(drafts, "is_frozen", lambda: False)

    def verdict(raw: dict[str, Any], v: str, sha: str | None = None) -> None:
        rec = drafts.Verdict(id=raw["id"], verdict=v, at="2026-12-08T12:00:00+01:00",  # type: ignore[arg-type]
                             draft_sha256=sha or drafts.draft_sha(raw))  # fmt: skip
        with (tmp_path / "review.jsonl").open("a", encoding="utf-8") as f:
            f.write(rec.model_dump_json() + "\n")

    verdict(raws[0], "approved")
    verdict(raws[1], "rejected")
    verdict(raws[2], "approved", sha="0" * 64)  # approved an older version: stale
    assert drafts.status("A") == {"drafts": 3, "invalid": 0, "approved": 1, "rejected": 1,
                                  "pending": 0, "stale": 1}  # fmt: skip
    with pytest.raises(SystemExit):
        drafts.finalize()
    verdict(raws[2], "edited")
    drafts.finalize()
    cases = bench.read_jsonl(tests["A"], drafts.TrackACase)
    assert [c.id for c in cases] == [raws[0]["id"], raws[2]["id"]]
    assert cases[0].review is not None and cases[0].review.verdict == "approved"
    assert cases[1].review is not None and cases[1].review.verdict == "edited"
    assert all(c.author == "claude-draft" for c in cases)


def test_review_ui_builds() -> None:
    pytest.importorskip("gradio")
    from toolsmith.data.drafts import review_ui

    assert review_ui() is not None


def test_record_imports_agent_verdicts(tmp_path: Any, monkeypatch: pytest.MonkeyPatch) -> None:
    from toolsmith.data import drafts

    monkeypatch.setattr(drafts, "REVIEW_FILE", tmp_path / "review.jsonl")
    raw = built("A")[0][0]
    src = tmp_path / "v.jsonl"
    src.write_text(json.dumps({"id": raw["id"], "verdict": "approved"}) + "\n", encoding="utf-8")
    assert drafts.record("agent-x", src) == "recorded 1 verdicts from agent-x"
    v = drafts.load_verdicts()[raw["id"]]
    assert v.reviewer == "agent-x" and v.draft_sha256 == drafts.draft_sha(raw)
    src.write_text(json.dumps({"id": raw["id"], "verdict": "edited"}) + "\n", encoding="utf-8")
    with pytest.raises(ValueError):
        drafts.record("agent-x", src)


def test_track_b_view_date_reaches_context() -> None:
    """Regression: build_b used to drop `view_date` (found by the 2026-12-09 review, B-030)."""
    from datetime import date

    rec = next(r for raw, r, _ in built("B") if raw["id"] == "B-030")
    assert rec.context.view_date == date(2027, 2, 9)
    assert {v.label for v in rec.context.visible_items} >= {"Landlord viewing"}
