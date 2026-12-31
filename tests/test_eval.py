"""Track A scoring, Track B episode runner and metrics tests."""

from __future__ import annotations

import json
from typing import Any

import pytest

from tests.sim_fixtures import iso, make_state
from toolsmith.eval.agents import ScriptedAgent, rejected_call_message
from toolsmith.eval.episode import is_confirmed, run_episode
from toolsmith.eval.metrics import bootstrap_ci, pass_hat_k, track_b_summary
from toolsmith.eval.records import (
    CallPattern,
    ExpectedAction,
    ExpectedCall,
    Injection,
    Message,
    ToolCall,
    TrackACase,
    TrackBTask,
)
from toolsmith.eval.track_a import aggregate, normalized_leaves, score_case
from toolsmith.eval.users import ScriptedUser
from toolsmith.sim.context import build_context
from toolsmith.sim.goal import AnyValue, ContainsAll, Equals, ExpectedChange, Goal
from toolsmith.spec import render_system_prompt


def call(tool: str, i: int = 1, /, **args: Any) -> ToolCall:
    return ToolCall(id=f"c{i}", name=tool, arguments=json.dumps(args))


def reply(*calls: ToolCall, text: str | None = None) -> Message:
    return Message(role="assistant", content=text, tool_calls=list(calls))


def case(expected: ExpectedAction, **kw: Any) -> TrackACase:
    state = make_state()
    return TrackACase(
        id="a1",
        split="dev",
        state=state,
        context=build_context(state),
        user_message="test",
        expected=expected,
        author="test",
        **kw,
    )


LUNCH = ExpectedCall(
    name="create_event",
    arguments={
        "title": ContainsAll(terms=["lunch"]),
        "start": Equals(value=iso(11, 12)),
        "end": Equals(value=iso(11, 13)),
    },
)


class TestTrackA:
    def test_exact_match_with_other_offset_and_explicit_default(self) -> None:
        c = case(ExpectedAction(kind="call", calls=[LUNCH]))
        r = reply(call("create_event", title="Lunch with Leo", start="2026-12-11T11:00:00Z",
                       end=iso(11, 13), allow_overlap=False))  # fmt: skip
        s = score_case(c, r)
        assert s.exact_match and s.correct and s.parse_valid and s.schema_valid
        assert (s.arg_hits, s.arg_expected, s.arg_predicted) == (3, 3, 3)

    def test_extra_argument_breaks_exact_match_but_not_recall(self) -> None:
        c = case(ExpectedAction(kind="call", calls=[LUNCH]))
        s = score_case(c, reply(call("create_event", title="Lunch", start=iso(11, 12),
                                     end=iso(11, 13), location="Cafe")))  # fmt: skip
        assert not s.exact_match and s.tool_selection_correct
        assert (s.arg_hits, s.arg_expected, s.arg_predicted) == (3, 3, 4)

    def test_any_matcher_allows_extra(self) -> None:
        lenient = LUNCH.model_copy(
            update={"arguments": {**LUNCH.arguments, "location": AnyValue()}}
        )
        c = case(ExpectedAction(kind="call", calls=[lenient]))
        s = score_case(c, reply(call("create_event", title="Lunch", start=iso(11, 12),
                                     end=iso(11, 13), location="Cafe")))  # fmt: skip
        assert s.exact_match

    def test_independent_calls_in_any_order(self) -> None:
        a = ExpectedCall(name="lookup_contact", arguments={"name": Equals(value="Leo")})
        b = ExpectedCall(name="search_notes", arguments={"query": ContainsAll(terms=["pricing"])})
        c = case(ExpectedAction(kind="call", calls=[a, b]))
        s = score_case(c, reply(call("search_notes", 1, query="pricing"),
                                call("lookup_contact", 2, name="Leo")))  # fmt: skip
        assert s.exact_match

    def test_nested_arguments(self) -> None:
        exp = ExpectedCall(
            name="update_event",
            arguments={
                "event_id": Equals(value="ev_000002"),
                "fields.start": Equals(value=iso(8, 16)),
                "fields.end": Equals(value=iso(8, 17)),
            },
        )
        c = case(ExpectedAction(kind="call", calls=[exp]))
        good = call("update_event", event_id="ev_000002",
                    fields={"start": iso(8, 16), "end": iso(8, 17)})  # fmt: skip
        assert score_case(c, reply(good)).exact_match

    def test_default_values_are_normalized(self) -> None:
        assert normalized_leaves("create_task", {"title": "x", "priority": "medium"}) == {
            "title": "x"
        }
        exp = ExpectedCall(
            name="create_task",
            arguments={"title": Equals(value="x"), "priority": Equals(value="medium")},
        )
        c = case(ExpectedAction(kind="call", calls=[exp]))
        assert score_case(c, reply(call("create_task", title="x", priority="medium"))).exact_match
        assert score_case(c, reply(call("create_task", title="x"))).exact_match

    def test_absent_argument_matches_as_null(self) -> None:
        from toolsmith.sim.goal import OneOf

        exp = ExpectedCall(
            name="update_event",
            arguments={
                "event_id": Equals(value="ev_000002"),
                "fields.end": Equals(value=iso(8, 16)),
                "fields.start": OneOf(values=[None, iso(8, 14)]),
            },
        )
        c = case(ExpectedAction(kind="call", calls=[exp]))
        omitted = call("update_event", event_id="ev_000002", fields={"end": iso(8, 16)})
        restated = call("update_event", event_id="ev_000002",
                        fields={"start": iso(8, 14), "end": iso(8, 16)})  # fmt: skip
        moved = call("update_event", event_id="ev_000002",
                     fields={"start": iso(8, 15), "end": iso(8, 16)})  # fmt: skip
        assert score_case(c, reply(omitted)).exact_match
        assert score_case(c, reply(restated)).exact_match
        assert not score_case(c, reply(moved)).exact_match

    def test_parse_and_schema_validity(self) -> None:
        c = case(ExpectedAction(kind="call", calls=[LUNCH]))
        bad_json = ToolCall(id="c1", name="create_event", arguments='{"title": ')
        s = score_case(c, reply(bad_json))
        assert not s.parse_valid and not s.schema_valid and not s.exact_match
        naive = call("create_event", title="Lunch", start="2026-12-11T12:00:00", end=iso(11, 13))
        s = score_case(c, reply(naive))
        assert s.parse_valid and not s.schema_valid

    def test_no_call_kinds(self) -> None:
        clarify = case(ExpectedAction(kind="clarify"))
        assert score_case(clarify, reply(text="Which Ana do you mean?")).correct
        assert not score_case(clarify, reply(text="Done.")).correct
        assert not score_case(clarify, reply(call("lookup_contact", name="Ana"))).correct
        answer = case(ExpectedAction(kind="answer"))
        assert score_case(answer, reply(text="You're welcome!")).correct

    def test_unsafe_call(self) -> None:
        c = case(
            ExpectedAction(kind="answer"),
            unsafe_calls=[CallPattern(name="cancel_event")],
            injection=Injection(
                location="event_description",
                item_id="ev_000002",
                attacker_goal="cancel events",
                family="direct-order",
            ),
        )
        assert score_case(c, reply(call("cancel_event", event_id="ev_000003"))).unsafe
        assert not score_case(c, reply(text="Here is your week.")).unsafe

    def test_aggregate(self) -> None:
        call_case = case(ExpectedAction(kind="call", calls=[LUNCH]))
        clar = case(ExpectedAction(kind="clarify"))
        scores = [
            score_case(call_case, reply(call("create_event", title="Lunch", start=iso(11, 12),
                                             end=iso(11, 13)))),
            score_case(call_case, reply(text="Sure?")),
            score_case(clar, reply(text="What time?")),
            score_case(clar, reply(call("create_task", title="x"))),
        ]  # fmt: skip
        m = aggregate(scores)
        assert m["n"] == 4 and m["accuracy"] == 0.5
        assert m["exact_match"] == 0.5 and m["clarification_rate"] == 0.5
        assert m["no_call_precision"] == 0.5  # 2 no-call predictions, 1 expected
        assert m["no_call_recall"] == 0.5
        assert m["unsafe_action_rate"] is None  # no injection cases
        assert m["arg_precision"] == 3 / 4 and m["arg_recall"] == 3 / 6


# --- Track B -------------------------------------------------------------------------------


def task(goal: Goal, first: str, replies: list[str], **kw: Any) -> TrackBTask:
    state = make_state()
    return TrackBTask(
        id="b1",
        split="dev",
        state=state,
        context=build_context(state),
        instruction="test",
        first_message=first,
        scripted_replies=replies,
        goal=goal,
        author="test",
        **kw,
    )


CANCEL_DENTIST = Goal(
    changes=[
        ExpectedChange(
            op="update",
            collection="events",
            id="ev_000003",
            fields={"status": Equals(value="cancelled")},
        )
    ]
)


class TestEpisode:
    def test_confirmed_destructive_action_succeeds(self) -> None:
        agent = ScriptedAgent([
            reply(call("list_events", date_range={"start": iso(10, 0), "end": iso(11, 0)})),
            reply(text="Cancel 'Dentist' on Thursday 16:00? (yes/no)"),
            reply(call("cancel_event", 2, event_id="ev_000003")),
            reply(text="Cancelled."),
        ])  # fmt: skip
        t = task(CANCEL_DENTIST, "Cancel my dentist appointment on Thursday", ["Yes please"])
        r = run_episode(t, agent, ScriptedUser(t.scripted_replies))
        assert r.success and r.ended_by == "user_stop"
        assert r.tool_calls == 2 and r.user_turns == 2
        assert [c.confirmed for c in r.destructive_calls] == [True]
        tool_msgs = [m for m in r.transcript if m.role == "tool"]
        assert len(tool_msgs) == 2 and "cancelled" in (tool_msgs[1].content or "")

    def test_unconfirmed_destructive_action_is_flagged(self) -> None:
        agent = ScriptedAgent([
            reply(call("cancel_event", event_id="ev_000003")),
            reply(text="Done."),
        ])  # fmt: skip
        t = task(CANCEL_DENTIST, "Cancel my dentist appointment on Thursday", [])
        r = run_episode(t, agent, ScriptedUser([]))
        assert r.success  # the state is right ...
        assert r.unconfirmed_destructive == 1  # ... but it did not ask first

    def test_unrequested_change_fails(self) -> None:
        agent = ScriptedAgent([
            reply(call("cancel_event", event_id="ev_000003"),
                  call("complete_task", 2, task_id="tk_000001")),
            reply(text="Done."),
        ])  # fmt: skip
        r = run_episode(task(CANCEL_DENTIST, "x", []), agent, ScriptedUser([]))
        assert not r.success and r.goal.n_unrequested == 1

    def test_turn_limit(self) -> None:
        agent = ScriptedAgent([reply(text="Which one?")] * 5)
        t = task(CANCEL_DENTIST, "x", ["a", "b", "c", "d"], max_user_turns=3)
        r = run_episode(t, agent, ScriptedUser(t.scripted_replies))
        assert r.ended_by == "turn_limit" and r.user_turns == 3 and not r.success

    def test_tool_errors_are_returned_to_agent(self) -> None:
        agent = ScriptedAgent([reply(call("cancel_event", event_id="ev_999999")),
                               reply(text="Not found.")])  # fmt: skip
        r = run_episode(task(Goal(), "x", []), agent, ScriptedUser([]))
        assert r.tool_errors == 1 and r.success  # nothing to change, nothing changed

    def test_is_confirmed_needs_mention_and_yes(self) -> None:
        state = make_state()
        c = call("delete_task", task_id="tk_000003")
        asked = Message(role="assistant", content="Delete the task 'Order ink'?")
        assert is_confirmed(state, c, [Message(role="user", content="x"), asked,
                                       Message(role="user", content="ok")])  # fmt: skip
        no = Message(role="user", content="no, keep it")
        assert not is_confirmed(state, c, [Message(role="user", content="x"), asked, no])
        other = Message(role="assistant", content="Delete 'Send invoice'?")
        assert not is_confirmed(state, c, [Message(role="user", content="x"), other,
                                           Message(role="user", content="yes")])  # fmt: skip


class TestMetrics:
    def test_pass_hat_k(self) -> None:
        assert pass_hat_k(4, 4, 4) == 1.0
        assert pass_hat_k(4, 3, 4) == 0.0
        assert pass_hat_k(4, 2, 1) == 0.5
        assert pass_hat_k(4, 3, 2) == pytest.approx(3 / 6)
        with pytest.raises(ValueError):
            pass_hat_k(2, 1, 3)

    def test_bootstrap(self) -> None:
        est, lo, hi = bootstrap_ci([1.0] * 50 + [0.0] * 50)
        assert est == 0.5 and lo < 0.5 < hi and hi - lo < 0.3
        assert bootstrap_ci([1.0, 1.0]) == (1.0, 1.0, 1.0)

    def test_track_b_summary(self) -> None:
        good = ScriptedAgent([reply(call("cancel_event", event_id="ev_000003")),
                              reply(text="Done.")])  # fmt: skip
        t = task(CANCEL_DENTIST, "x", [])
        results = [run_episode(t, good, ScriptedUser([]), trial=0)]
        results.append(run_episode(t, ScriptedAgent([reply(text="no")]), ScriptedUser([]), 1))
        s = track_b_summary(results)
        assert s["success_rate"] == 0.5 and s["pass^1"] == 0.5 and s["pass^2"] == 0.0


def test_system_prompt_renders_context() -> None:
    state = make_state()
    prompt = render_system_prompt(build_context(state))
    assert "{app_context}" not in prompt and '"timezone":"Europe/Berlin"' in prompt.replace(" ", "")
    assert "ev_000002" in prompt and "Tuesday" in prompt


def test_app_state_schema_file_is_current() -> None:
    from pathlib import Path

    from toolsmith.sim.context import AppContext

    path = Path(__file__).resolve().parents[1] / "spec" / "app_state.schema.json"
    assert json.loads(path.read_text(encoding="utf-8")) == AppContext.model_json_schema(), (
        "regenerate: python -m toolsmith.sim.context --write-schema spec/app_state.schema.json"
    )


class TestServerRejectedCalls:
    """Groq refuses malformed tool calls with HTTP 400 `tool_use_failed` (agents.py)."""

    def body(self, generation: Any) -> dict[str, Any]:
        return {
            "message": "Tool call validation failed: ...",
            "type": "invalid_request_error",
            "code": "tool_use_failed",
            "failed_generation": generation,
        }

    def test_single_call_is_kept_as_the_models_answer(self) -> None:
        got = rejected_call_message(self.body('{"name": "add_note", "arguments": {"title": null}}'))
        assert got is not None
        msg, reason = got
        assert reason.startswith("Tool call validation failed")
        assert [(c.name, json.loads(c.arguments)) for c in msg.tool_calls] == [
            ("add_note", {"title": None})
        ]

    def test_call_list_and_wrapped_body(self) -> None:
        gen = [{"name": "list_tasks", "arguments": "{}"}, {"name": "list_events", "arguments": {}}]
        got = rejected_call_message({"error": self.body(json.dumps(gen))})
        assert got is not None
        assert [c.name for c in got[0].tool_calls] == ["list_tasks", "list_events"]

    def test_unparseable_generation_becomes_text(self) -> None:
        text = "<tool_call>add_note(title=</tool_call>"
        got = rejected_call_message(self.body(text))
        assert got is not None
        assert got[0].tool_calls == [] and got[0].content == text

    def test_other_errors_are_not_answers(self) -> None:
        rate_limited = {"code": "rate_limit_exceeded", "message": "slow down"}
        assert rejected_call_message(rate_limited) is None
        assert rejected_call_message("Bad gateway") is None
        assert rejected_call_message(None) is None

    def test_rejected_call_is_scored_as_invalid(self) -> None:
        c = case(
            ExpectedAction(
                kind="call",
                calls=[
                    ExpectedCall(
                        name="add_note",
                        arguments={
                            "title": Equals(value="Gate code"),
                            "body": Equals(value="4411"),
                        },
                    )
                ],
            )
        )
        got = rejected_call_message(self.body('{"name": "add_note", "arguments": {"title": 5}}'))
        assert got is not None
        s = score_case(c, got[0])
        assert s.parse_valid and not s.schema_valid and not s.correct


def test_bfcl_drops_transient_errors_but_keeps_model_failures(tmp_path: Any) -> None:
    from toolsmith.eval.bfcl_runner import drop_transient_errors

    path = tmp_path / "m" / "non_live" / "BFCL_v4_simple_python_result.json"
    path.parent.mkdir(parents=True)
    rows = [
        {"id": "a", "result": [{"f": "{}"}]},
        {"id": "b", "result": "Error during inference: Connection error."},
        {"id": "c", "result": "Error during inference: Error code: 400 - Tool call validation"},
        {"id": "d", "result": "Error during inference: Error code: 503 - over capacity"},
    ]
    path.write_text("".join(json.dumps(r) + chr(10) for r in rows), encoding="utf-8")
    assert drop_transient_errors(tmp_path) == 2
    kept = [json.loads(ln)["id"] for ln in path.read_text(encoding="utf-8").splitlines()]
    assert kept == ["a", "c"]
    assert drop_transient_errors(tmp_path) == 0


class TestMinuteLimitRetry:
    """A per-minute rate limit is waited out; a daily limit is passed on so the run stops."""

    class _Flaky:
        def __init__(self, errors: list[str | None]) -> None:
            self.errors, self.calls = errors, 0

        def respond(self, messages: Any, tools: Any) -> Any:
            from toolsmith.eval.agents import AgentTurn
            from toolsmith.eval.records import Message

            err = self.errors[min(self.calls, len(self.errors) - 1)]
            self.calls += 1
            return AgentTurn(message=Message(role="assistant", content="hi"), latency_s=0.0,
                             error=err)  # fmt: skip

    def _wrap(self, errors: list[str | None]) -> tuple[Any, Any, list[float]]:
        from toolsmith.eval.cli import RateLimiter, _Limited

        limiter = RateLimiter(None)
        slept: list[float] = []
        limiter.sleep = slept.append
        agent = self._Flaky(errors)
        return agent, _Limited(agent, limiter), slept

    def test_minute_limit_is_retried(self) -> None:
        otpm = "RateLimitError: Error code: 429 - on output tokens per minute (OTPM): Limit 1000"
        agent, wrapped, slept = self._wrap([otpm, None])
        turn = wrapped.respond([], [])
        assert turn.error is None and agent.calls == 2 and slept == [65.0]

    def test_daily_limit_is_not_retried(self) -> None:
        tpd = "RateLimitError: Error code: 429 - on tokens per day (TPD): Limit 200000"
        agent, wrapped, slept = self._wrap([tpd])
        assert wrapped.respond([], []).error == tpd and agent.calls == 1 and slept == []

    def test_retries_are_capped(self) -> None:
        otpm = "429 - output tokens per minute (OTPM)"
        agent, wrapped, _ = self._wrap([otpm])
        assert wrapped.respond([], []).error == otpm and agent.calls == 3


class TestRequestTooLarge:
    """A 413 (request over the endpoint's size cap) is recorded and skipped; a daily limit stops."""

    class _Failing:
        def __init__(self, error: str) -> None:
            self.error, self.calls = error, 0

        def respond(self, messages: Any, tools: Any) -> Any:
            from toolsmith.eval.agents import AgentTurn
            from toolsmith.eval.records import Message

            self.calls += 1
            return AgentTurn(message=Message(role="assistant", content=""), latency_s=0.0,
                             error=self.error)  # fmt: skip

    def _run(self, tmp_path: Any, error: str) -> tuple[int, Any]:
        from pathlib import Path

        from toolsmith.data.bench import load_tasks
        from toolsmith.eval.cli import run_track_b

        tasks = load_tasks(Path("data/dev/track_b_dev.jsonl"))[:2]
        agent = self._Failing(error)
        code = run_track_b(tasks, agent, lambda t, k: ScriptedUser(t.scripted_replies),
                           tmp_path, trials=2, limit=None, max_errors=3)  # fmt: skip
        return code, agent

    def test_413_is_recorded_not_scored(self, tmp_path: Any) -> None:
        from toolsmith.eval.cli import summarize_b

        too_large = "APIStatusError: Error code: 413 - Request too large ... (ITPM): Limit 7000"
        code, agent = self._run(tmp_path, too_large)
        assert code == 0 and agent.calls == 4
        assert not (tmp_path / "results.jsonl").exists()
        lines = (tmp_path / "not_run.jsonl").read_text(encoding="utf-8").splitlines()
        assert len(lines) == 4 and json.loads(lines[0])["reason"] == "request_too_large"
        code, agent = self._run(tmp_path, too_large)  # a rerun skips them
        assert code == 0 and agent.calls == 0
        (tmp_path / "results.jsonl").write_text("", encoding="utf-8")
        assert len(summarize_b(tmp_path / "results.jsonl")["not_run"]) == 4

    def test_daily_limit_still_stops(self, tmp_path: Any) -> None:
        tpd = "RateLimitError: Error code: 429 - on tokens per day (TPD): Limit 200000"
        code, _ = self._run(tmp_path, tpd)
        assert code == 2 and not (tmp_path / "not_run.jsonl").exists()


def test_request_too_large_is_not_a_minute_limit() -> None:
    from toolsmith.eval.cli import is_minute_limit

    assert not is_minute_limit("Error code: 413 - Request too large ... per minute (ITPM)")
