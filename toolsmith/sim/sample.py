"""Seeded generator of realistic Planner states with invented content.

Used by tests, the demo and (from Phase 2) the annotation tool, which shows Rohan sampled states to
write cases against. Names are invented combinations; email addresses use the reserved
example.com/.org/.net domains, so no real person or mailbox is referenced.

    python -m toolsmith.sim.sample --seed 7 --out state.json
"""

from __future__ import annotations

import argparse
import hashlib
import random
from datetime import date, datetime, time, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

from toolsmith.sim.models import Contact, Event, Interval, Note, PlannerState, Task

TIMEZONES = ["Europe/Berlin", "Europe/London", "America/New_York", "Asia/Kolkata", "Asia/Tokyo"]
FIRST = [
    "Ana",
    "Ben",
    "Chloe",
    "Dev",
    "Elif",
    "Farid",
    "Greta",
    "Hugo",
    "Ines",
    "Jonas",
    "Kemi",
    "Leo",
    "Maya",
    "Nils",
    "Olga",
    "Priya",
    "Quinn",
    "Rosa",
    "Sami",
    "Tomas",
]
LAST = [
    "Alder",
    "Brook",
    "Castell",
    "Dunmore",
    "Ellery",
    "Fenwick",
    "Garrow",
    "Holt",
    "Ivers",
    "Jarrow",
    "Kessler",
    "Lomax",
    "Marsh",
    "Norwell",
    "Orme",
    "Pryce",
]
COMPANIES = ["Northwind Labs", "Bluefield Studio", "Kestrel Analytics", "Harbor & Pine", None]
DOMAINS = ["example.com", "example.org", "example.net"]
MEETINGS = [
    "Standup",
    "1:1",
    "Design review",
    "Sprint planning",
    "Budget sync",
    "Customer call",
    "Hiring panel",
    "Roadmap review",
    "Retro",
    "Coffee chat",
]
PERSONAL = ["Dentist", "Gym", "Lunch", "Pick up parcel", "Yoga", "Call plumber", "Haircut"]
LOCATIONS = ["Room 2.14", "Zoom", "Cafe Lindner", "Main office", None, None]
PROJECTS = ["Website relaunch", "Q1 planning", "Home", "Hiring", None]
TASKS = [
    "Draft agenda",
    "Review contract",
    "Send invoice",
    "Book flights",
    "Renew passport",
    "Update slides",
    "Reply to landlord",
    "Order printer ink",
    "Write release notes",
    "Prepare onboarding doc",
    "Pay electricity bill",
    "Collect receipts",
]
NOTE_TITLES = [
    "Meeting notes",
    "Ideas",
    "Packing list",
    "Interview feedback",
    "Recipe",
    "Onboarding checklist",
    "Questions for vendor",
]
NOTE_BODIES = [
    "Follow up on pricing and timeline.",
    "Bring laptop charger and badge.",
    "Candidate strong on system design; weaker on testing.",
    "Ask about support hours and data export.",
    "Try the new cafe near the office.",
    "Agree owners for each action item before Friday.",
]


def _id(rng: random.Random, prefix: str, taken: set[str]) -> str:
    while True:
        h = hashlib.sha256(f"{prefix}{rng.random()}".encode()).hexdigest()[:6]
        if f"{prefix}_{h}" not in taken:
            taken.add(f"{prefix}_{h}")
            return f"{prefix}_{h}"


def sample_state(
    seed: int, now: datetime | None = None, timezone: str | None = None
) -> PlannerState:
    rng = random.Random(seed)
    tzname = timezone or rng.choice(TIMEZONES)
    tz = ZoneInfo(tzname)
    if now is None:
        day = date(2026, 12, 1) + timedelta(days=rng.randrange(60))
        now = datetime.combine(day, time(rng.randrange(8, 18), rng.choice([0, 15, 30, 45])), tz)
    now = now.astimezone(tz)
    taken: set[str] = set()
    monday = now.date() - timedelta(days=now.weekday())

    contacts: dict[str, Contact] = {}
    names = rng.sample([f"{first} {last}" for first in FIRST for last in LAST], 12)
    for name in names:
        first, last = name.lower().split()
        busy = []
        for _ in range(rng.randrange(2, 7)):
            d = monday + timedelta(days=rng.randrange(14))
            st = datetime.combine(d, time(rng.randrange(9, 17), rng.choice([0, 30])), tz)
            busy.append(Interval(start=st, end=st + timedelta(minutes=rng.choice([30, 60, 90]))))
        c = Contact(
            id=_id(rng, "ct", taken),
            name=name,
            email=f"{first}.{last}@{rng.choice(DOMAINS)}",
            phone=f"+1-555-01{rng.randrange(10, 99)}" if rng.random() < 0.6 else None,
            company=rng.choice(COMPANIES),
            busy=sorted(busy, key=lambda b: b.start),
        )
        contacts[c.id] = c

    events: dict[str, Event] = {}
    contact_ids = list(contacts)
    for _ in range(rng.randrange(12, 20)):
        d = monday + timedelta(days=rng.randrange(-7, 21))
        work = rng.random() < 0.7
        if work and d.weekday() >= 5:
            d -= timedelta(days=d.weekday() - 4)
        st = datetime.combine(d, time(rng.randrange(8, 19), rng.choice([0, 30])), tz)
        en = st + timedelta(minutes=rng.choice([30, 45, 60, 90]))
        if any(st < e.end and e.start < en for e in events.values()):
            continue  # keep the sample free of overlaps; conflicts are created by cases
        ev = Event(
            id=_id(rng, "ev", taken),
            title=rng.choice(MEETINGS if work else PERSONAL),
            start=st,
            end=en,
            attendees=rng.sample(contact_ids, rng.randrange(0, 3)) if work else [],
            location=rng.choice(LOCATIONS),
        )
        events[ev.id] = ev

    tasks: dict[str, Task] = {}
    for title in rng.sample(TASKS, rng.randrange(6, 10)):
        due = now.date() + timedelta(days=rng.randrange(-3, 15)) if rng.random() < 0.7 else None
        tk = Task(
            id=_id(rng, "tk", taken),
            title=title,
            due=due,
            priority=rng.choice(["low", "medium", "medium", "high"]),
            project=rng.choice(PROJECTS),
        )
        if rng.random() < 0.2:
            tk.status = "completed"
            tk.completed_at = now - timedelta(days=rng.randrange(1, 5))
        tasks[tk.id] = tk

    notes: dict[str, Note] = {}
    for title in rng.sample(NOTE_TITLES, rng.randrange(3, 6)):
        linked = rng.choice([*events, None, None]) if events else None
        nt = Note(
            id=_id(rng, "nt", taken),
            title=title,
            body=rng.choice(NOTE_BODIES),
            linked_id=linked,
            created_at=now - timedelta(days=rng.randrange(1, 30), hours=rng.randrange(24)),
        )
        notes[nt.id] = nt

    return PlannerState(
        now=now,
        timezone=tzname,
        events=events,
        tasks=tasks,
        notes=notes,
        contacts=contacts,
        id_seed=seed,
    )


def main() -> None:
    parser = argparse.ArgumentParser(description="Write a sampled Planner state as JSON.")
    parser.add_argument("--seed", type=int, default=0)
    parser.add_argument("--out", type=Path, required=True)
    args = parser.parse_args()
    state = sample_state(args.seed)
    args.out.write_text(state.model_dump_json(indent=2) + "\n", encoding="utf-8")
    print(
        f"{args.out}: {len(state.events)} events, {len(state.tasks)} tasks, "
        f"{len(state.notes)} notes, {len(state.contacts)} contacts, now={state.now}"
    )


if __name__ == "__main__":
    main()
