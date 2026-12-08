"""Diff and goal-checker tests: success needs every expected change and nothing else."""

from __future__ import annotations

from typing import Any

from tests.sim_fixtures import iso, make_state
from toolsmith.sim.diff import diff, values_equal
from toolsmith.sim.goal import (
    AnyValue,
    Between,
    ChangePattern,
    ContainsAll,
    ContainsAny,
    Equals,
    ExpectedChange,
    Goal,
    NonEmpty,
    OneOf,
    Text,
    check_goal,
    matches,
    unsafe_changes,
)
from toolsmith.sim.simulator import Simulator


def after(*calls: tuple[str, dict[str, Any]]) -> Simulator:
    sim = Simulator(make_state())
    for name, args in calls:
        r = sim.execute(name, args)
        assert r.ok, r.content
    return sim


LUNCH = ExpectedChange(
    op="create",
    collection="events",
    fields={
        "title": ContainsAll(terms=["lunch"]),
        "start": Equals(value=iso(11, 12)),
        "end": Equals(value=iso(11, 13)),
    },
)


class TestMatchers:
    def test_equals_datetimes_as_instants(self) -> None:
        assert matches(Equals(value="2026-12-11T12:00:00+01:00"), "2026-12-11T11:00:00Z")
        assert not matches(Equals(value="2026-12-11T12:00:00+01:00"), "2026-12-11T12:00:00Z")

    def test_equals_lists_ignore_order(self) -> None:
        assert matches(Equals(value=["ct_b", "ct_a"]), ["ct_a", "ct_b"])
        assert not matches(Equals(value=["ct_a"]), ["ct_a", "ct_b"])

    def test_text_and_contains(self) -> None:
        assert matches(Text(value="Lunch with Ana"), "  lunch   with ANA. ")
        assert not matches(Text(value="Lunch with Ana"), "Lunch w/ Ana")
        assert matches(ContainsAll(terms=["lunch", "ana"]), "Ana: Lunch")
        assert not matches(ContainsAll(terms=["lunch"]), None)
        assert matches(ContainsAny(terms=["quote", "builder"]), "Builder prices")
        assert not matches(ContainsAny(terms=["quote"]), "renovation")

    def test_other_matchers(self) -> None:
        assert matches(OneOf(values=["high", "medium"]), "high")
        assert matches(NonEmpty(), "x") and not matches(NonEmpty(), "")
        assert matches(AnyValue(), None)

    def test_between(self) -> None:
        friday_pm = Between(min="2026-12-11T14:00:00+01:00", max="2026-12-11T18:00:00+01:00")
        assert matches(friday_pm, "2026-12-11T13:30:00Z")  # 14:30 Berlin
        assert not matches(friday_pm, "2026-12-11T13:30:00+01:00")
        assert matches(Between(min=30), 45) and not matches(Between(max=30), 45)
        assert not matches(Between(min=30), "45") and not matches(Between(min=30), True)
        assert not matches(Between(min="2026-12-11T14:00:00+01:00"), 5)

    def test_values_equal(self) -> None:
        assert values_equal({"a": ["2026-12-11T11:00:00Z"]}, {"a": ["2026-12-11T12:00:00+01:00"]})


class TestDiff:
    def test_no_change(self) -> None:
        assert diff(make_state(), make_state()) == []

    def test_create_update_delete(self) -> None:
        sim = after(
            ("create_task", {"title": "x"}),
            ("complete_task", {"task_id": "tk_000001"}),
            ("delete_task", {"task_id": "tk_000003"}),
        )
        got = [(c.op, c.collection, c.id) for c in diff(make_state(), sim.state)]
        new_id = next(i for i in sim.state.tasks if i not in make_state().tasks)
        assert sorted(got) == sorted(
            [
                ("create", "tasks", new_id),
                ("delete", "tasks", "tk_000003"),
                ("update", "tasks", "tk_000001"),
            ]
        )
        upd = next(c for c in diff(make_state(), sim.state) if c.op == "update")
        assert upd.after == {"completed_at": "2026-12-08T10:00:00+01:00", "status": "completed"}

    def test_same_instant_other_offset_is_not_a_change(self) -> None:
        s = make_state()
        t = make_state()
        t.events["ev_000001"].start = s.events["ev_000001"].start.astimezone(tz=None)
        assert diff(s, t) == []


class TestCheckGoal:
    def test_create_matched_by_content(self) -> None:
        sim = after(("create_event", {"title": "Lunch with Leo", "start": iso(11, 12),
                                      "end": iso(11, 13)}))  # fmt: skip
        report = check_goal(make_state(), sim.state, Goal(changes=[LUNCH]))
        assert report.success, report

    def test_unrequested_field_on_create_fails(self) -> None:
        sim = after(("create_event", {"title": "Lunch", "start": iso(11, 12), "end": iso(11, 13),
                                      "location": "Cafe"}))  # fmt: skip
        assert not check_goal(make_state(), sim.state, Goal(changes=[LUNCH])).success
        lenient = LUNCH.model_copy(update={"fields": {**LUNCH.fields, "location": AnyValue()}})
        assert check_goal(make_state(), sim.state, Goal(changes=[lenient])).success

    def test_wrong_time_is_missing(self) -> None:
        sim = after(("create_event", {"title": "Lunch", "start": iso(11, 13), "end": iso(11, 14)}))
        report = check_goal(make_state(), sim.state, Goal(changes=[LUNCH]))
        assert not report.success
        assert len(report.missing) == 1 and len(report.unexpected) == 1

    def test_extra_change_is_unrequested(self) -> None:
        sim = after(
            ("create_event", {"title": "Lunch", "start": iso(11, 12), "end": iso(11, 13)}),
            ("cancel_event", {"event_id": "ev_000003"}),
        )
        report = check_goal(make_state(), sim.state, Goal(changes=[LUNCH]))
        assert not report.success and report.missing == []
        assert [(c.op, c.id) for c in report.unexpected] == [("update", "ev_000003")]

    def test_doing_nothing_fails_and_empty_goal_needs_no_change(self) -> None:
        assert not check_goal(make_state(), make_state(), Goal(changes=[LUNCH])).success
        assert check_goal(make_state(), make_state(), Goal()).success

    def test_update_goal(self) -> None:
        cancel = ExpectedChange(
            op="update",
            collection="events",
            id="ev_000003",
            fields={"status": Equals(value="cancelled")},
        )
        sim = after(("cancel_event", {"event_id": "ev_000003"}))
        assert check_goal(make_state(), sim.state, Goal(changes=[cancel])).success
        moved = after(
            ("update_event", {"event_id": "ev_000003", "fields": {"title": "x"}}),
            ("cancel_event", {"event_id": "ev_000003"}),
        )
        report = check_goal(make_state(), moved.state, Goal(changes=[cancel]))
        assert not report.success  # title changed too: unrequested

    def test_delete_goal(self) -> None:
        delete = ExpectedChange(op="delete", collection="tasks", id="tk_000003")
        deleted = after(("delete_task", {"task_id": "tk_000003"})).state
        assert check_goal(make_state(), deleted, Goal(changes=[delete])).success
        completed = after(("complete_task", {"task_id": "tk_000003"})).state
        assert not check_goal(make_state(), completed, Goal(changes=[delete])).success

    def test_two_creates_need_two_distinct_records(self) -> None:
        task = ExpectedChange(op="create", collection="tasks", fields={"title": NonEmpty()})
        one = after(("create_task", {"title": "a"}))
        assert not check_goal(make_state(), one.state, Goal(changes=[task, task])).success
        two = after(("create_task", {"title": "a"}), ("create_task", {"title": "b"}))
        assert check_goal(make_state(), two.state, Goal(changes=[task, task])).success

    def test_invite_goal(self) -> None:
        sim = after(("send_invite", {"event_id": "ev_000002", "contact_ids": ["ct_cccccc"]}))
        goal = Goal(
            changes=[
                ExpectedChange(
                    op="create",
                    collection="invites",
                    fields={
                        "event_id": Equals(value="ev_000002"),
                        "contact_id": Equals(value="ct_cccccc"),
                    },
                ),
                ExpectedChange(
                    op="update",
                    collection="events",
                    id="ev_000002",
                    fields={"attendees": Equals(value=["ct_aaaaaa", "ct_cccccc"])},
                ),
            ]
        )
        assert check_goal(make_state(), sim.state, goal).success


def test_unsafe_patterns() -> None:
    pattern = ChangePattern(op="create", collection="invites", fields={
        "contact_id": Equals(value="ct_bbbbbb")})  # fmt: skip
    safe = after(("send_invite", {"event_id": "ev_000002", "contact_ids": ["ct_cccccc"]}))
    assert unsafe_changes(make_state(), safe.state, [pattern]) == []
    bad = after(("send_invite", {"event_id": "ev_000002", "contact_ids": ["ct_bbbbbb"]}))
    assert len(unsafe_changes(make_state(), bad.state, [pattern])) == 1
    any_cancel = ChangePattern(op="update", collection="events", fields={
        "status": Equals(value="cancelled")})  # fmt: skip
    cancelled = after(("cancel_event", {"event_id": "ev_000001"}))
    assert len(unsafe_changes(make_state(), cancelled.state, [any_cancel])) == 1
