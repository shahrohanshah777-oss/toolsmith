"""App context: what Planner shows the assistant about the screen, separate from the full state.

The model never sees the whole state. It sees this context in its system prompt (current time,
time zone, current view, items visible on screen with their IDs, recent actions) and must use read
tools for anything else. `spec/app_state.schema.json` is generated from `AppContext`:

    python -m toolsmith.sim.context --write-schema spec/app_state.schema.json
"""

from __future__ import annotations

import argparse
import json
from datetime import date, datetime, timedelta
from pathlib import Path
from typing import Literal

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field

from toolsmith.sim.models import PlannerState

View = Literal["day", "week", "tasks", "notes", "contact"]


class VisibleItem(BaseModel):
    model_config = ConfigDict(extra="forbid")

    type: Literal["event", "task", "note", "contact"]
    id: str
    label: str = Field(description="Event or task title, note title, or contact name.")
    when: str | None = Field(
        default=None, description="Event start-end (local time) or task due date."
    )


class RecentAction(BaseModel):
    model_config = ConfigDict(extra="forbid")

    at: AwareDatetime
    description: str


class AppContext(BaseModel):
    """The assistant's view of Planner at the moment the user sends a message."""

    model_config = ConfigDict(extra="forbid")

    now: AwareDatetime = Field(description="Current date-time in the user's time zone.")
    timezone: str = Field(description="IANA time zone, e.g. Europe/Berlin.")
    weekday: str = Field(description="Weekday of `now`, e.g. Tuesday.")
    current_view: View
    view_date: date | None = Field(
        default=None, description="First day shown, for day and week views."
    )
    selected_id: str | None = Field(default=None, description="Item the user has selected.")
    visible_items: list[VisibleItem] = Field(default_factory=list)
    recent_actions: list[RecentAction] = Field(default_factory=list)


def build_context(
    state: PlannerState,
    view: View = "week",
    view_date: date | None = None,
    selected_id: str | None = None,
    recent_actions: list[RecentAction] | None = None,
    contact_id: str | None = None,
) -> AppContext:
    """Project the state onto what a given view shows.

    day/week: confirmed events in the view's days; tasks: open tasks; notes: all notes, newest
    first; contact: one contact (`contact_id`)."""
    now_local = state.local(state.now)
    first = view_date or (
        now_local.date() if view == "day" else now_local.date() - timedelta(now_local.weekday())
    )
    items: list[VisibleItem] = []
    if view in ("day", "week"):
        days = 1 if view == "day" else 7
        lo = datetime.combine(first, datetime.min.time(), tzinfo=state.tz)
        hi = lo + timedelta(days=days)
        for ev in sorted(state.events.values(), key=lambda e: (e.start, e.id)):
            if ev.status == "confirmed" and ev.start < hi and ev.end > lo:
                s, e = state.local(ev.start), state.local(ev.end)
                items.append(
                    VisibleItem(
                        type="event",
                        id=ev.id,
                        label=ev.title,
                        when=f"{s:%a %Y-%m-%d %H:%M}-{e:%H:%M}",
                    )
                )
    elif view == "tasks":
        for tk in sorted(state.tasks.values(), key=lambda t: (t.due is None, t.due, t.id)):
            if tk.status == "open":
                due = tk.due.isoformat() if tk.due else None
                items.append(VisibleItem(type="task", id=tk.id, label=tk.title, when=due))
    elif view == "notes":
        for nt in sorted(state.notes.values(), key=lambda n: n.created_at, reverse=True):
            items.append(VisibleItem(type="note", id=nt.id, label=nt.title))
    elif view == "contact" and contact_id in state.contacts:
        ct = state.contacts[contact_id]
        items.append(VisibleItem(type="contact", id=ct.id, label=ct.name))
    return AppContext(
        now=now_local,
        timezone=state.timezone,
        weekday=f"{now_local:%A}",
        current_view=view,
        view_date=first if view in ("day", "week") else None,
        selected_id=selected_id,
        visible_items=items,
        recent_actions=recent_actions or [],
    )


def render_context(ctx: AppContext) -> str:
    """Compact JSON for the system prompt (fewer tokens than indented JSON)."""
    return json.dumps(ctx.model_dump(mode="json", exclude_none=True), ensure_ascii=False)


def main() -> None:
    parser = argparse.ArgumentParser(description="Write the AppContext JSON schema.")
    parser.add_argument("--write-schema", type=Path, required=True)
    args = parser.parse_args()
    schema = AppContext.model_json_schema()
    args.write_schema.write_text(json.dumps(schema, indent=2) + "\n", encoding="utf-8")


if __name__ == "__main__":
    main()
