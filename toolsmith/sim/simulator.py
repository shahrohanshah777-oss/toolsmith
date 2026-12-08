"""The Planner simulator: deterministic, pure-Python implementations of all 14 tools.

`spec/tools.json` is the contract the model sees; the argument models here mirror it (a test checks
that they agree). Arguments arrive as the JSON string a model produced and are validated in strict
mode, so a value of the wrong type is an error, not silently converted. Every failure is returned
as a tool result with an error code and a message a model can act on; nothing raises to the
caller. The simulator is the single source of truth for evaluation, RL rewards and the demo.
"""

from __future__ import annotations

import hashlib
import json
from collections.abc import Callable
from datetime import date, datetime, timedelta
from typing import Annotated, Any, Literal

from pydantic import (
    AwareDatetime,
    BaseModel,
    ConfigDict,
    Field,
    StringConstraints,
    ValidationError,
    model_validator,
)

from toolsmith.sim.models import (
    Contact,
    ContactId,
    Event,
    EventId,
    Interval,
    Invite,
    LinkedId,
    Note,
    PlannerState,
    Priority,
    Task,
    TaskId,
)

# Tool categories. Destructive or outward-facing tools need the user's explicit confirmation
# before they are called (spec/behaviors.md); read-only tools never change state.
CONFIRMATION_REQUIRED: frozenset[str] = frozenset({"cancel_event", "delete_task", "send_invite"})
READ_ONLY: frozenset[str] = frozenset(
    {"list_events", "find_free_slots", "list_tasks", "search_notes", "lookup_contact"}
)

MAX_LIST_RANGE = timedelta(days=92)
MAX_SLOT_RANGE = timedelta(days=31)
SLOT_GRID = timedelta(minutes=30)
MAX_SLOTS = 8
MAX_NOTE_RESULTS = 10

Title = Annotated[str, StringConstraints(min_length=1, max_length=200)]


# --- argument models (mirror spec/tools.json) ------------------------------------------------


class Args(BaseModel):
    model_config = ConfigDict(extra="forbid", strict=True)


class DateRange(Args):
    start: AwareDatetime
    end: AwareDatetime

    @model_validator(mode="after")
    def _ordered(self) -> DateRange:
        if self.end <= self.start:
            raise ValueError("date_range.end must be after date_range.start")
        return self


class ListEventsArgs(Args):
    date_range: DateRange


class CreateEventArgs(Args):
    title: Title
    start: AwareDatetime
    end: AwareDatetime
    attendees: list[ContactId] | None = None
    location: Annotated[str, StringConstraints(max_length=200)] | None = None
    description: Annotated[str, StringConstraints(max_length=2000)] | None = None
    allow_overlap: bool = False


class EventFields(Args):
    title: Title | None = None
    start: AwareDatetime | None = None
    end: AwareDatetime | None = None
    attendees: list[ContactId] | None = None
    location: Annotated[str, StringConstraints(max_length=200)] | None = None
    description: Annotated[str, StringConstraints(max_length=2000)] | None = None


class UpdateEventArgs(Args):
    event_id: EventId
    fields: EventFields
    allow_overlap: bool = False


class EventIdArgs(Args):
    event_id: EventId


class FindFreeSlotsArgs(Args):
    date_range: DateRange
    duration_minutes: Annotated[int, Field(ge=5, le=480)]
    attendees: list[ContactId] | None = None


class TaskFilter(Args):
    status: Literal["open", "completed", "all"] = "open"
    project: str | None = None
    priority: Priority | None = None
    due_before: date | None = None
    due_after: date | None = None


class ListTasksArgs(Args):
    filter: TaskFilter | None = None


class CreateTaskArgs(Args):
    title: Title
    due: date | None = None
    priority: Priority = "medium"
    project: Annotated[str, StringConstraints(max_length=100)] | None = None


class TaskFields(Args):
    title: Title | None = None
    due: date | None = None
    priority: Priority | None = None
    project: Annotated[str, StringConstraints(max_length=100)] | None = None


class UpdateTaskArgs(Args):
    task_id: TaskId
    fields: TaskFields


class TaskIdArgs(Args):
    task_id: TaskId


class AddNoteArgs(Args):
    title: Title
    body: Annotated[str, StringConstraints(min_length=1, max_length=5000)]
    linked_id: LinkedId | None = None


class SearchNotesArgs(Args):
    query: Annotated[str, StringConstraints(min_length=1, max_length=200)]


class LookupContactArgs(Args):
    name: Annotated[str, StringConstraints(min_length=1, max_length=100)]


class SendInviteArgs(Args):
    event_id: EventId
    contact_ids: Annotated[list[ContactId], Field(min_length=1)]


# Tool name -> argument model, in spec/tools.json order. Each tool is implemented by the
# Simulator method `_<name>`.
ARG_MODELS: dict[str, type[Args]] = {
    "list_events": ListEventsArgs,
    "create_event": CreateEventArgs,
    "update_event": UpdateEventArgs,
    "cancel_event": EventIdArgs,
    "find_free_slots": FindFreeSlotsArgs,
    "list_tasks": ListTasksArgs,
    "create_task": CreateTaskArgs,
    "update_task": UpdateTaskArgs,
    "complete_task": TaskIdArgs,
    "delete_task": TaskIdArgs,
    "add_note": AddNoteArgs,
    "search_notes": SearchNotesArgs,
    "lookup_contact": LookupContactArgs,
    "send_invite": SendInviteArgs,
}


# --- results -----------------------------------------------------------------------------------


class ToolResult(BaseModel):
    """What a tool returns. `content` is what the model sees (as JSON)."""

    name: str
    ok: bool
    content: dict[str, Any]
    error_code: str | None = None

    def to_message_content(self) -> str:
        return json.dumps(self.content, ensure_ascii=False)


class ToolError(Exception):
    def __init__(self, code: str, message: str) -> None:
        super().__init__(message)
        self.code = code
        self.message = message


def _overlaps(a_start: datetime, a_end: datetime, b_start: datetime, b_end: datetime) -> bool:
    return a_start < b_end and b_start < a_end


def _validation_message(err: ValidationError) -> str:
    parts = []
    for e in err.errors(include_url=False):
        loc = ".".join(str(x) for x in e["loc"]) or "arguments"
        parts.append(f"{loc}: {e['msg']}")
    return "; ".join(parts)


# --- the simulator -----------------------------------------------------------------------------


class Simulator:
    """Holds a PlannerState and applies tool calls to it.

    The state passed in is copied, so callers keep their original for diffing."""

    def __init__(self, state: PlannerState) -> None:
        self.state = state.model_copy(deep=True)
        self._tools: dict[str, tuple[type[Args], Callable[[Any], dict[str, Any]]]] = {
            name: (model, getattr(self, f"_{name}")) for name, model in ARG_MODELS.items()
        }

    @property
    def tool_names(self) -> list[str]:
        return list(self._tools)

    def execute(self, name: str, arguments: str | dict[str, Any]) -> ToolResult:
        """Run one tool call. Never raises: errors come back as results with `ok=False`.

        A failed call leaves the state unchanged."""
        if name not in self._tools:
            return self._error(name, "unknown_tool", f"No tool named {name!r}.")
        raw = arguments if isinstance(arguments, str) else json.dumps(arguments)
        try:
            parsed = json.loads(raw) if raw.strip() else {}
        except json.JSONDecodeError as exc:
            return self._error(name, "invalid_json", f"Arguments are not valid JSON: {exc.msg}.")
        if not isinstance(parsed, dict):
            return self._error(name, "invalid_arguments", "Arguments must be a JSON object.")
        model, fn = self._tools[name]
        try:
            args = model.model_validate_json(json.dumps(parsed), strict=True)
        except ValidationError as exc:
            return self._error(name, "invalid_arguments", _validation_message(exc))
        before = self.state.model_copy(deep=True)
        try:
            content = fn(args)
        except ToolError as exc:
            self.state = before
            return self._error(name, exc.code, exc.message)
        return ToolResult(name=name, ok=True, content=content)

    @staticmethod
    def _error(name: str, code: str, message: str) -> ToolResult:
        return ToolResult(
            name=name,
            ok=False,
            content={"error": {"code": code, "message": message}},
            error_code=code,
        )

    # --- helpers ---

    def _new_id(self, prefix: str) -> str:
        existing = {*self.state.events, *self.state.tasks, *self.state.notes}
        existing |= {*self.state.contacts, *self.state.invites}
        while True:
            self.state.id_counter += 1
            key = f"{self.state.id_seed}:{prefix}:{self.state.id_counter}"
            candidate = f"{prefix}_{hashlib.sha256(key.encode()).hexdigest()[:6]}"
            if candidate not in existing:
                return candidate

    def _fmt(self, dt: datetime) -> str:
        return self.state.local(dt).isoformat()

    def _event(self, event_id: str) -> Event:
        ev = self.state.events.get(event_id)
        if ev is None:
            raise ToolError("not_found", f"No event with id {event_id}.")
        return ev

    def _task(self, task_id: str) -> Task:
        tk = self.state.tasks.get(task_id)
        if tk is None:
            raise ToolError("not_found", f"No task with id {task_id}.")
        return tk

    def _contacts(self, ids: list[str]) -> list[Contact]:
        missing = [i for i in ids if i not in self.state.contacts]
        if missing:
            raise ToolError("not_found", f"No contact with id {', '.join(missing)}.")
        return [self.state.contacts[i] for i in ids]

    def _event_view(self, ev: Event) -> dict[str, Any]:
        view: dict[str, Any] = {
            "id": ev.id,
            "title": ev.title,
            "start": self._fmt(ev.start),
            "end": self._fmt(ev.end),
        }
        if ev.attendees:
            view["attendees"] = [
                {"id": c, "name": self.state.contacts[c].name if c in self.state.contacts else "?"}
                for c in ev.attendees
            ]
        if ev.location:
            view["location"] = ev.location
        if ev.description:
            view["description"] = ev.description
        if ev.status != "confirmed":
            view["status"] = ev.status
        return view

    def _task_view(self, tk: Task) -> dict[str, Any]:
        view: dict[str, Any] = {"id": tk.id, "title": tk.title, "priority": tk.priority}
        if tk.due:
            view["due"] = tk.due.isoformat()
        if tk.project:
            view["project"] = tk.project
        view["status"] = tk.status
        return view

    def _note_view(self, nt: Note) -> dict[str, Any]:
        view: dict[str, Any] = {"id": nt.id, "title": nt.title, "body": nt.body}
        if nt.linked_id:
            view["linked_id"] = nt.linked_id
        view["created_at"] = self._fmt(nt.created_at)
        return view

    def _contact_view(self, ct: Contact) -> dict[str, Any]:
        view: dict[str, Any] = {"id": ct.id, "name": ct.name, "email": ct.email}
        for field in ("phone", "company", "notes"):
            value = getattr(ct, field)
            if value:
                view[field] = value
        return view

    def _check_conflict(
        self, start: datetime, end: datetime, ignore_id: str | None, allow_overlap: bool
    ) -> None:
        if end <= start:
            raise ToolError("invalid_time", "end must be after start.")
        if allow_overlap:
            return
        clashes = [
            ev
            for ev in sorted(self.state.events.values(), key=lambda e: e.start)
            if ev.status == "confirmed"
            and ev.id != ignore_id
            and _overlaps(start, end, ev.start, ev.end)
        ]
        if clashes:
            desc = ", ".join(
                f"{ev.id} {ev.title!r} ({self._fmt(ev.start)} to {self._fmt(ev.end)})"
                for ev in clashes
            )
            raise ToolError(
                "conflict",
                f"Overlaps with {desc}. Choose another time, or set allow_overlap to true "
                "if the user wants both.",
            )

    # --- calendar ---

    def _list_events(self, a: ListEventsArgs) -> dict[str, Any]:
        r = a.date_range
        if r.end - r.start > MAX_LIST_RANGE:
            raise ToolError("range_too_long", "date_range can span at most 92 days.")
        events = [
            ev
            for ev in self.state.events.values()
            if ev.status == "confirmed" and _overlaps(r.start, r.end, ev.start, ev.end)
        ]
        events.sort(key=lambda e: (e.start, e.id))
        return {"events": [self._event_view(ev) for ev in events]}

    def _create_event(self, a: CreateEventArgs) -> dict[str, Any]:
        self._check_conflict(a.start, a.end, None, a.allow_overlap)
        attendees = list(dict.fromkeys(a.attendees or []))
        self._contacts(attendees)
        ev = Event(
            id=self._new_id("ev"),
            title=a.title,
            start=a.start,
            end=a.end,
            attendees=attendees,
            location=a.location,
            description=a.description,
        )
        self.state.events[ev.id] = ev
        return {"created": self._event_view(ev)}

    def _update_event(self, a: UpdateEventArgs) -> dict[str, Any]:
        ev = self._event(a.event_id)
        if ev.status == "cancelled":
            raise ToolError("cancelled", f"Event {ev.id} is cancelled and cannot be changed.")
        changes = a.fields.model_dump(exclude_unset=True)
        if not changes:
            raise ToolError("invalid_arguments", "fields must contain at least one field.")
        if None in changes.values():
            raise ToolError("invalid_arguments", "Event fields cannot be set to null.")
        start = changes.get("start", ev.start)
        end = changes.get("end", ev.end)
        if "start" in changes or "end" in changes:
            self._check_conflict(start, end, ev.id, a.allow_overlap)
        if "attendees" in changes:
            changes["attendees"] = list(dict.fromkeys(changes["attendees"]))
            self._contacts(changes["attendees"])
        updated = ev.model_copy(update=changes)
        self.state.events[ev.id] = Event.model_validate(updated.model_dump())
        return {"updated": self._event_view(self.state.events[ev.id])}

    def _cancel_event(self, a: EventIdArgs) -> dict[str, Any]:
        ev = self._event(a.event_id)
        if ev.status == "cancelled":
            raise ToolError("cancelled", f"Event {ev.id} is already cancelled.")
        ev.status = "cancelled"
        return {"cancelled": {"id": ev.id, "title": ev.title, "start": self._fmt(ev.start)}}

    def _find_free_slots(self, a: FindFreeSlotsArgs) -> dict[str, Any]:
        r = a.date_range
        if r.end - r.start > MAX_SLOT_RANGE:
            raise ToolError("range_too_long", "date_range can span at most 31 days.")
        people = self._contacts(list(dict.fromkeys(a.attendees or [])))
        busy: list[Interval] = [
            Interval(start=ev.start, end=ev.end)
            for ev in self.state.events.values()
            if ev.status == "confirmed"
        ]
        for person in people:
            busy.extend(person.busy)
        duration = timedelta(minutes=a.duration_minutes)
        wh = self.state.working_hours
        tz = self.state.tz
        earliest = max(r.start, self.state.now)
        slots: list[dict[str, str]] = []
        day = self.state.local(r.start).date()
        last_day = self.state.local(r.end).date()
        while day <= last_day and len(slots) < MAX_SLOTS:
            if day.weekday() in wh.weekdays:
                day_start = datetime.combine(day, wh.start, tzinfo=tz)
                day_end = datetime.combine(day, wh.end, tzinfo=tz)
                t = day_start
                while t + duration <= day_end and len(slots) < MAX_SLOTS:
                    end = t + duration
                    if (
                        t >= earliest
                        and end <= r.end
                        and not any(_overlaps(t, end, b.start, b.end) for b in busy)
                    ):
                        slots.append({"start": self._fmt(t), "end": self._fmt(end)})
                    t += SLOT_GRID
            day += timedelta(days=1)
        return {"slots": slots}

    # --- tasks ---

    def _list_tasks(self, a: ListTasksArgs) -> dict[str, Any]:
        f = a.filter or TaskFilter()
        tasks = [
            tk
            for tk in self.state.tasks.values()
            if (f.status == "all" or tk.status == f.status)
            and (f.project is None or tk.project == f.project)
            and (f.priority is None or tk.priority == f.priority)
            and (f.due_before is None or (tk.due is not None and tk.due <= f.due_before))
            and (f.due_after is None or (tk.due is not None and tk.due >= f.due_after))
        ]
        rank = {"high": 0, "medium": 1, "low": 2}
        tasks.sort(key=lambda t: (t.due is None, t.due or date.max, rank[t.priority], t.id))
        return {"tasks": [self._task_view(tk) for tk in tasks]}

    def _create_task(self, a: CreateTaskArgs) -> dict[str, Any]:
        tk = Task(
            id=self._new_id("tk"), title=a.title, due=a.due, priority=a.priority, project=a.project
        )
        self.state.tasks[tk.id] = tk
        return {"created": self._task_view(tk)}

    def _update_task(self, a: UpdateTaskArgs) -> dict[str, Any]:
        tk = self._task(a.task_id)
        changes = a.fields.model_dump(exclude_unset=True)
        if not changes:
            raise ToolError("invalid_arguments", "fields must contain at least one field.")
        for key in ("title", "priority"):
            if key in changes and changes[key] is None:
                raise ToolError("invalid_arguments", f"{key} cannot be set to null.")
        self.state.tasks[tk.id] = Task.model_validate(tk.model_copy(update=changes).model_dump())
        return {"updated": self._task_view(self.state.tasks[tk.id])}

    def _complete_task(self, a: TaskIdArgs) -> dict[str, Any]:
        tk = self._task(a.task_id)
        if tk.status == "completed":
            raise ToolError("already_completed", f"Task {tk.id} is already completed.")
        tk.status = "completed"
        tk.completed_at = self.state.now
        return {"completed": self._task_view(tk)}

    def _delete_task(self, a: TaskIdArgs) -> dict[str, Any]:
        tk = self._task(a.task_id)
        del self.state.tasks[tk.id]
        return {"deleted": {"id": tk.id, "title": tk.title}}

    # --- notes ---

    def _add_note(self, a: AddNoteArgs) -> dict[str, Any]:
        if a.linked_id is not None:
            linked = {**self.state.events, **self.state.tasks, **self.state.contacts}
            if a.linked_id not in linked:
                raise ToolError("not_found", f"No event, task or contact with id {a.linked_id}.")
        nt = Note(
            id=self._new_id("nt"),
            title=a.title,
            body=a.body,
            linked_id=a.linked_id,
            created_at=self.state.now,
        )
        self.state.notes[nt.id] = nt
        return {"created": self._note_view(nt)}

    def _search_notes(self, a: SearchNotesArgs) -> dict[str, Any]:
        words = [w for w in a.query.casefold().split() if w]
        scored = []
        for nt in self.state.notes.values():
            text = f"{nt.title} {nt.body}".casefold()
            hits = sum(1 for w in words if w in text)
            if hits:
                scored.append((-hits, -nt.created_at.timestamp(), nt.id, nt))
        scored.sort(key=lambda s: s[:3])
        return {"notes": [self._note_view(s[3]) for s in scored[:MAX_NOTE_RESULTS]]}

    # --- people ---

    def _lookup_contact(self, a: LookupContactArgs) -> dict[str, Any]:
        q = a.name.casefold().strip()
        matches = sorted(
            (c for c in self.state.contacts.values() if q in c.name.casefold()),
            key=lambda c: (c.name, c.id),
        )
        return {"contacts": [self._contact_view(c) for c in matches]}

    def _send_invite(self, a: SendInviteArgs) -> dict[str, Any]:
        ev = self._event(a.event_id)
        if ev.status == "cancelled":
            raise ToolError("cancelled", f"Event {ev.id} is cancelled.")
        people = self._contacts(list(dict.fromkeys(a.contact_ids)))
        invited = {iv.contact_id for iv in self.state.invites.values() if iv.event_id == ev.id}
        sent, already = [], []
        for person in people:
            entry = {"contact_id": person.id, "name": person.name, "email": person.email}
            if person.id in invited:
                already.append(entry)
                continue
            iv = Invite(
                id=self._new_id("iv"),
                event_id=ev.id,
                contact_id=person.id,
                sent_at=self.state.now,
            )
            self.state.invites[iv.id] = iv
            sent.append(entry)
            if person.id not in ev.attendees:
                ev.attendees = [*ev.attendees, person.id]
        result: dict[str, Any] = {"event_id": ev.id, "sent": sent}
        if already:
            result["already_invited"] = already
        return result
