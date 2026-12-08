"""A small hand-built Planner state shared by the simulator, goal and scoring tests.

Now is Tuesday 2026-12-08 10:00 in Europe/Berlin (UTC+01:00)."""

from __future__ import annotations

from datetime import date, datetime, timedelta
from zoneinfo import ZoneInfo

from toolsmith.sim.models import Contact, Event, Interval, Note, PlannerState, Task

TZ = ZoneInfo("Europe/Berlin")


def at(day: int, hour: int, minute: int = 0) -> datetime:
    """A Berlin time in December 2026."""
    return datetime(2026, 12, day, hour, minute, tzinfo=TZ)


def iso(day: int, hour: int, minute: int = 0) -> str:
    return at(day, hour, minute).isoformat()


def make_state() -> PlannerState:
    ana = Contact(
        id="ct_aaaaaa",
        name="Ana Alder",
        email="ana.alder@example.com",
        busy=[Interval(start=at(9, 9), end=at(9, 12))],
    )
    anabel = Contact(id="ct_bbbbbb", name="Anabel Brook", email="anabel@example.org")
    leo = Contact(
        id="ct_cccccc",
        name="Leo Marsh",
        email="leo.marsh@example.net",
        notes="Prefers mornings.",
    )
    events = [
        Event(id="ev_000001", title="Standup", start=at(8, 9), end=at(8, 9, 15)),
        Event(
            id="ev_000002",
            title="Design review",
            start=at(8, 14),
            end=at(8, 15),
            attendees=["ct_aaaaaa"],
            location="Room 2.14",
        ),
        Event(id="ev_000003", title="Dentist", start=at(10, 16), end=at(10, 17)),
        Event(
            id="ev_000004",
            title="Old offsite",
            start=at(9, 13),
            end=at(9, 14),
            status="cancelled",
        ),
    ]
    tasks = [
        Task(id="tk_000001", title="Send invoice", due=date(2026, 12, 9), priority="high"),
        Task(id="tk_000002", title="Book flights", due=date(2026, 12, 15), project="Travel"),
        Task(id="tk_000003", title="Order ink", priority="low"),
        Task(
            id="tk_000004",
            title="Renew passport",
            status="completed",
            completed_at=at(7, 12),
        ),
    ]
    notes = [
        Note(
            id="nt_000001",
            title="Vendor questions",
            body="Ask about pricing and data export.",
            created_at=at(1, 10),
        ),
        Note(
            id="nt_000002",
            title="Pricing ideas",
            body="Tiered pricing for teams.",
            linked_id="ev_000002",
            created_at=at(5, 10),
        ),
    ]
    return PlannerState(
        now=at(8, 10),
        timezone="Europe/Berlin",
        events={e.id: e for e in events},
        tasks={t.id: t for t in tasks},
        notes={n.id: n for n in notes},
        contacts={c.id: c for c in (ana, anabel, leo)},
        id_seed=1,
    )


ONE_HOUR = timedelta(hours=1)
