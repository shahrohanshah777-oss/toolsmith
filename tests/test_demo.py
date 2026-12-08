"""Demo session tests (pure Python) and a check that the Gradio UI builds."""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pytest

from tests.sim_fixtures import make_state
from toolsmith.demo import Session
from toolsmith.eval.agents import ScriptedAgent
from toolsmith.eval.records import Message, ToolCall


def turn(text: str | None = None, *calls: tuple[str, dict[str, object]]) -> Message:
    tcs = [ToolCall(id=f"c{i}", name=n, arguments=json.dumps(a)) for i, (n, a) in enumerate(calls)]
    return Message(role="assistant", content=text, tool_calls=tcs)


def test_guarded_call_pauses_and_runs_on_confirm() -> None:
    agent = ScriptedAgent([
        turn(None, ("cancel_event", {"event_id": "ev_000003"})),
        turn("Cancelled your dentist appointment."),
    ])  # fmt: skip
    s = Session(make_state(), agent)
    s.send("cancel the dentist")
    assert s.awaiting_confirmation and "cancel_event" in s.pending_description()
    assert s.sim.state.events["ev_000003"].status == "confirmed"
    s.decide(True)
    assert not s.awaiting_confirmation
    assert s.sim.state.events["ev_000003"].status == "cancelled"
    assert s.chat_history()[-1]["content"].startswith("Cancelled")


def test_rejection_goes_back_to_agent() -> None:
    agent = ScriptedAgent([
        turn(None, ("delete_task", {"task_id": "tk_000003"}), ("create_task", {"title": "x"})),
        turn("OK, I kept the task."),
    ])  # fmt: skip
    s = Session(make_state(), agent)
    s.send("delete the ink task and add x")
    s.decide(False)
    assert "tk_000003" in s.sim.state.tasks
    assert any(t.title == "x" for t in s.sim.state.tasks.values())  # queued call still ran
    tool_msgs = [m.content or "" for m in s.transcript if m.role == "tool"]
    assert "user_rejected" in tool_msgs[0]
    with pytest.raises(RuntimeError):
        s.pending.append(ToolCall(id="z", name="delete_task", arguments="{}"))
        s.send("again")


def test_ui_builds() -> None:
    pytest.importorskip("gradio")
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "app"))
    import planner_app

    args = argparse.Namespace(
        base_url="http://localhost:1/v1", model="m", api_key_env=None, seed=7, port=0
    )
    demo = planner_app.build_ui(args)
    assert demo is not None
    assert "Week of" in planner_app.calendar_md(make_state())
