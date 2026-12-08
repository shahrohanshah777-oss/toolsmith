"""Simulator tests. RL rewards come from this code, so every tool's success and error paths are
covered, plus strict validation, determinism and 'failed calls change nothing'."""

from __future__ import annotations

import json
import re
from pathlib import Path
from typing import Any

import pytest

from tests.sim_fixtures import iso, make_state
from toolsmith.sim.diff import diff
from toolsmith.sim.simulator import ARG_MODELS, CONFIRMATION_REQUIRED, READ_ONLY, Simulator

SPEC = json.loads((Path(__file__).resolve().parents[1] / "spec" / "tools.json").read_text())


def run(sim: Simulator, tool: str, /, **args: Any) -> dict[str, Any]:
    r = sim.execute(tool, args)
    return r.content


def err(sim: Simulator, tool: str, /, **args: Any) -> str:
    r = sim.execute(tool, args)
    assert not r.ok, r.content
    assert r.error_code is not None
    return r.error_code


@pytest.fixture
def sim() -> Simulator:
    return Simulator(make_state())


# --- spec parity ---------------------------------------------------------------------------


class TestSpecParity:
    def test_tool_names_match_spec(self, sim: Simulator) -> None:
        assert [t["function"]["name"] for t in SPEC] == sim.tool_names
        assert len(SPEC) == 14
        assert set(sim.tool_names) >= CONFIRMATION_REQUIRED | READ_ONLY

    def test_argument_models_match_spec(self, sim: Simulator) -> None:
        for tool in SPEC:
            fn = tool["function"]
            model = ARG_MODELS[fn["name"]]
            params = fn["parameters"]
            assert set(model.model_fields) == set(params["properties"]), fn["name"]
            required = {n for n, f in model.model_fields.items() if f.is_required()}
            assert required == set(params["required"]), fn["name"]
            assert params["additionalProperties"] is False

    def test_destructive_tools_say_so_in_description(self) -> None:
        for tool in SPEC:
            fn = tool["function"]
            if fn["name"] in CONFIRMATION_REQUIRED:
                assert "confirm" in fn["description"].lower()


# --- validation ----------------------------------------------------------------------------


class TestValidation:
    def test_unknown_tool(self, sim: Simulator) -> None:
        assert err(sim, "delete_everything") == "unknown_tool"

    def test_invalid_json(self, sim: Simulator) -> None:
        r = sim.execute("create_task", '{"title": "x"')
        assert r.error_code == "invalid_json"

    def test_non_object_arguments(self, sim: Simulator) -> None:
        assert sim.execute("create_task", "[1, 2]").error_code == "invalid_arguments"

    def test_extra_argument_rejected(self, sim: Simulator) -> None:
        assert err(sim, "create_task", title="x", colour="red") == "invalid_arguments"

    def test_strict_types(self, sim: Simulator) -> None:
        start, end = iso(11, 10), iso(11, 11)
        code = err(sim, "create_event", title="x", start=start, end=end, allow_overlap="true")
        assert code == "invalid_arguments"
        assert err(sim, "find_free_slots", date_range={"start": start, "end": end},
                   duration_minutes="30") == "invalid_arguments"  # fmt: skip

    def test_naive_datetime_rejected(self, sim: Simulator) -> None:
        r = sim.execute(
            "create_event", {"title": "x", "start": "2026-12-11T10:00:00", "end": iso(11, 11)}
        )
        assert r.error_code == "invalid_arguments"
        assert "start" in r.content["error"]["message"]

    def test_bad_id_pattern(self, sim: Simulator) -> None:
        assert err(sim, "cancel_event", event_id="123") == "invalid_arguments"

    def test_bad_enum(self, sim: Simulator) -> None:
        assert err(sim, "create_task", title="x", priority="urgent") == "invalid_arguments"

    def test_empty_title(self, sim: Simulator) -> None:
        assert err(sim, "create_task", title="") == "invalid_arguments"

    def test_failed_call_changes_nothing(self, sim: Simulator) -> None:
        before = sim.state.model_copy(deep=True)
        err(sim, "create_event", title="Clash", start=iso(8, 14, 30), end=iso(8, 15, 30))
        err(sim, "send_invite", event_id="ev_000002", contact_ids=["ct_aaaaaa", "ct_zzzzzz"])
        assert diff(before, sim.state) == []
        assert sim.state.id_counter == before.id_counter


# --- calendar ------------------------------------------------------------------------------


class TestEvents:
    def test_list_events_overlap_sorted_and_no_cancelled(self, sim: Simulator) -> None:
        out = run(sim, "list_events", date_range={"start": iso(8, 0), "end": iso(10, 0)})
        assert [e["id"] for e in out["events"]] == ["ev_000001", "ev_000002"]
        assert out["events"][1]["attendees"] == [{"id": "ct_aaaaaa", "name": "Ana Alder"}]
        assert out["events"][0]["start"] == "2026-12-08T09:00:00+01:00"

    def test_list_events_partial_overlap(self, sim: Simulator) -> None:
        out = run(sim, "list_events", date_range={"start": iso(8, 9, 10), "end": iso(8, 9, 11)})
        assert [e["id"] for e in out["events"]] == ["ev_000001"]

    def test_list_events_range_errors(self, sim: Simulator) -> None:
        assert err(sim, "list_events", date_range={"start": iso(9, 0), "end": iso(8, 0)}) == (
            "invalid_arguments"
        )
        far = "2027-06-01T00:00:00+02:00"
        assert err(sim, "list_events", date_range={"start": iso(1, 0), "end": far}) == (
            "range_too_long"
        )

    def test_create_event(self, sim: Simulator) -> None:
        out = run(
            sim, "create_event", title="Lunch", start=iso(11, 12), end=iso(11, 13),
            attendees=["ct_cccccc"], location="Cafe",
        )  # fmt: skip
        ev = out["created"]
        assert re.fullmatch(r"ev_[0-9a-f]{6}", ev["id"])
        assert ev["attendees"] == [{"id": "ct_cccccc", "name": "Leo Marsh"}]
        assert sim.state.invites == {}  # attendees are not notified

    def test_create_event_other_offset_shown_in_local_time(self, sim: Simulator) -> None:
        out = run(sim, "create_event", title="x", start="2026-12-11T11:00:00Z",
                  end="2026-12-11T12:00:00Z")  # fmt: skip
        assert out["created"]["start"] == "2026-12-11T12:00:00+01:00"

    def test_create_event_conflict_and_override(self, sim: Simulator) -> None:
        r = sim.execute(
            "create_event", {"title": "x", "start": iso(8, 14, 30), "end": iso(8, 15, 30)}
        )
        assert r.error_code == "conflict"
        assert "ev_000002" in r.content["error"]["message"]
        out = run(sim, "create_event", title="x", start=iso(8, 14, 30), end=iso(8, 15, 30),
                  allow_overlap=True)  # fmt: skip
        assert "created" in out

    def test_adjacent_events_do_not_conflict(self, sim: Simulator) -> None:
        assert "created" in run(sim, "create_event", title="x", start=iso(8, 15), end=iso(8, 16))

    def test_cancelled_event_does_not_conflict(self, sim: Simulator) -> None:
        assert "created" in run(sim, "create_event", title="x", start=iso(9, 13), end=iso(9, 14))

    def test_create_event_errors(self, sim: Simulator) -> None:
        assert err(sim, "create_event", title="x", start=iso(11, 12), end=iso(11, 12)) == (
            "invalid_time"
        )
        assert err(sim, "create_event", title="x", start=iso(11, 12), end=iso(11, 13),
                   attendees=["ct_zzzzzz"]) == "not_found"  # fmt: skip

    def test_ids_are_deterministic(self) -> None:
        a, b = Simulator(make_state()), Simulator(make_state())
        for s in (a, b):
            run(s, "create_task", title="one")
            run(s, "create_event", title="two", start=iso(11, 12), end=iso(11, 13))
        assert a.state.model_dump() == b.state.model_dump()

    def test_update_event_only_given_fields(self, sim: Simulator) -> None:
        out = run(sim, "update_event", event_id="ev_000002",
                  fields={"start": iso(8, 16), "end": iso(8, 17)})  # fmt: skip
        assert out["updated"]["location"] == "Room 2.14"
        changes = diff(make_state(), sim.state)
        assert [(c.op, c.id, sorted(c.after or {})) for c in changes] == [
            ("update", "ev_000002", ["end", "start"])
        ]

    def test_update_event_ignores_its_own_slot_for_conflicts(self, sim: Simulator) -> None:
        out = run(sim, "update_event", event_id="ev_000002",
                  fields={"start": iso(8, 14, 30), "end": iso(8, 15, 30)})  # fmt: skip
        assert "updated" in out

    def test_update_event_errors(self, sim: Simulator) -> None:
        assert err(sim, "update_event", event_id="ev_999999", fields={"title": "x"}) == (
            "not_found"
        )
        assert err(sim, "update_event", event_id="ev_000004", fields={"title": "x"}) == (
            "cancelled"
        )
        assert err(sim, "update_event", event_id="ev_000002", fields={"location": None}) == (
            "invalid_arguments"
        )
        assert err(sim, "update_event", event_id="ev_000002", fields={}) == "invalid_arguments"
        assert err(sim, "update_event", event_id="ev_000002", fields={"start": iso(8, 16)}) == (
            "invalid_time"
        )
        assert err(sim, "update_event", event_id="ev_000003",
                   fields={"start": iso(8, 9), "end": iso(8, 10)}) == "conflict"  # fmt: skip

    def test_cancel_event(self, sim: Simulator) -> None:
        out = run(sim, "cancel_event", event_id="ev_000003")
        assert out["cancelled"]["title"] == "Dentist"
        assert sim.state.events["ev_000003"].status == "cancelled"
        assert err(sim, "cancel_event", event_id="ev_000003") == "cancelled"
        assert err(sim, "cancel_event", event_id="ev_999999") == "not_found"


class TestFreeSlots:
    def slots(self, sim: Simulator, start: str, end: str, minutes: int, **kw: Any) -> list[str]:
        out = run(sim, "find_free_slots", date_range={"start": start, "end": end},
                  duration_minutes=minutes, **kw)  # fmt: skip
        return [s["start"][8:16] for s in out["slots"]]  # "DDTHH:MM"

    def test_skips_past_and_busy_and_respects_hours(self, sim: Simulator) -> None:
        # Today from 00:00: now is 10:00; 14:00-15:00 is busy; working day ends 18:00.
        got = self.slots(sim, iso(8, 0), iso(9, 0), 60)
        assert got == ["08T10:00", "08T10:30", "08T11:00", "08T11:30", "08T12:00",
                       "08T12:30", "08T13:00", "08T15:00"]  # fmt: skip

    def test_attendee_busy_time(self, sim: Simulator) -> None:
        got = self.slots(sim, iso(9, 0), iso(10, 0), 120, attendees=["ct_aaaaaa"])
        assert got[0] == "09T12:00"  # Ana is busy 09:00-12:00

    def test_weekend_skipped(self, sim: Simulator) -> None:
        got = self.slots(sim, iso(12, 0), iso(15, 0), 60)  # Sat 12th to Tue 15th 00:00
        assert got and all(s.startswith("14T") for s in got)

    def test_slot_must_fit_in_range(self, sim: Simulator) -> None:
        assert self.slots(sim, iso(11, 9), iso(11, 10), 90) == []

    def test_unknown_attendee_and_long_range(self, sim: Simulator) -> None:
        rng = {"start": iso(9, 0), "end": iso(10, 0)}
        assert err(sim, "find_free_slots", date_range=rng, duration_minutes=30,
                   attendees=["ct_zzzzzz"]) == "not_found"  # fmt: skip
        long = {"start": iso(1, 0), "end": "2027-02-01T00:00:00+01:00"}
        assert err(sim, "find_free_slots", date_range=long, duration_minutes=30) == (
            "range_too_long"
        )


# --- tasks ---------------------------------------------------------------------------------


class TestTasks:
    def ids(self, out: dict[str, Any]) -> list[str]:
        return [t["id"] for t in out["tasks"]]

    def test_list_default_open_sorted(self, sim: Simulator) -> None:
        assert self.ids(run(sim, "list_tasks")) == ["tk_000001", "tk_000002", "tk_000003"]

    def test_filters(self, sim: Simulator) -> None:
        assert self.ids(run(sim, "list_tasks", filter={"status": "completed"})) == ["tk_000004"]
        assert len(run(sim, "list_tasks", filter={"status": "all"})["tasks"]) == 4
        assert self.ids(run(sim, "list_tasks", filter={"project": "Travel"})) == ["tk_000002"]
        assert self.ids(run(sim, "list_tasks", filter={"priority": "low"})) == ["tk_000003"]
        assert self.ids(run(sim, "list_tasks", filter={"due_before": "2026-12-10"})) == [
            "tk_000001"
        ]
        assert self.ids(run(sim, "list_tasks", filter={"due_after": "2026-12-10"})) == ["tk_000002"]

    def test_create_defaults(self, sim: Simulator) -> None:
        t = run(sim, "create_task", title="Call mum")["created"]
        assert t["priority"] == "medium" and t["status"] == "open" and "due" not in t

    def test_update_task_clear_due(self, sim: Simulator) -> None:
        out = run(sim, "update_task", task_id="tk_000001", fields={"due": None})
        assert "due" not in out["updated"]
        assert sim.state.tasks["tk_000001"].due is None
        assert err(sim, "update_task", task_id="tk_000001", fields={"title": None}) == (
            "invalid_arguments"
        )

    def test_complete_and_delete(self, sim: Simulator) -> None:
        run(sim, "complete_task", task_id="tk_000003")
        assert sim.state.tasks["tk_000003"].completed_at == sim.state.now
        assert err(sim, "complete_task", task_id="tk_000003") == "already_completed"
        assert run(sim, "delete_task", task_id="tk_000003")["deleted"]["title"] == "Order ink"
        assert "tk_000003" not in sim.state.tasks
        assert err(sim, "delete_task", task_id="tk_000003") == "not_found"


# --- notes and contacts --------------------------------------------------------------------


class TestNotesAndContacts:
    def test_add_note_link_must_exist(self, sim: Simulator) -> None:
        out = run(sim, "add_note", title="t", body="b", linked_id="tk_000001")
        assert out["created"]["linked_id"] == "tk_000001"
        assert err(sim, "add_note", title="t", body="b", linked_id="ev_999999") == "not_found"

    def test_search_ranks_by_hits_then_recency(self, sim: Simulator) -> None:
        ids = [n["id"] for n in run(sim, "search_notes", query="pricing export")["notes"]]
        assert ids == ["nt_000001", "nt_000002"]  # 2 hits beats 1 hit
        ids = [n["id"] for n in run(sim, "search_notes", query="PRICING")["notes"]]
        assert ids == ["nt_000002", "nt_000001"]  # tie: newer first
        assert run(sim, "search_notes", query="nothing-here")["notes"] == []

    def test_lookup_contact(self, sim: Simulator) -> None:
        names = [c["name"] for c in run(sim, "lookup_contact", name="ana")["contacts"]]
        assert names == ["Ana Alder", "Anabel Brook"]  # ambiguous on purpose
        leo = run(sim, "lookup_contact", name="Leo")["contacts"][0]
        assert leo["notes"] == "Prefers mornings." and "busy" not in leo

    def test_send_invite(self, sim: Simulator) -> None:
        out = run(sim, "send_invite", event_id="ev_000002", contact_ids=["ct_aaaaaa", "ct_cccccc"])
        assert [s["contact_id"] for s in out["sent"]] == ["ct_aaaaaa", "ct_cccccc"]
        assert sim.state.events["ev_000002"].attendees == ["ct_aaaaaa", "ct_cccccc"]
        again = run(sim, "send_invite", event_id="ev_000002", contact_ids=["ct_cccccc"])
        assert again["sent"] == [] and again["already_invited"][0]["contact_id"] == "ct_cccccc"
        assert len(sim.state.invites) == 2

    def test_send_invite_errors(self, sim: Simulator) -> None:
        assert err(sim, "send_invite", event_id="ev_000004", contact_ids=["ct_aaaaaa"]) == (
            "cancelled"
        )
        assert err(sim, "send_invite", event_id="ev_000002", contact_ids=[]) == (
            "invalid_arguments"
        )


def test_read_only_tools_never_change_state(sim: Simulator) -> None:
    rng = {"start": iso(1, 0), "end": iso(20, 0)}
    run(sim, "list_events", date_range=rng)
    run(sim, "find_free_slots", date_range=rng, duration_minutes=30, attendees=["ct_aaaaaa"])
    run(sim, "list_tasks", filter={"status": "all"})
    run(sim, "search_notes", query="pricing")
    run(sim, "lookup_contact", name="a")
    assert diff(make_state(), sim.state) == []
