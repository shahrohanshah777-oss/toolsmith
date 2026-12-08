"""Planner's state: the records the simulator stores and the tools read and change.

All date-times are timezone-aware. They are stored as given and shown to the model in the user's
time zone. Every record is a Pydantic model, so a state can be saved to and loaded from JSON
exactly (benchmark cases embed full states).
"""

from __future__ import annotations

from datetime import date, datetime, time
from typing import Annotated, Literal
from zoneinfo import ZoneInfo

from pydantic import AwareDatetime, BaseModel, ConfigDict, Field, StringConstraints, field_validator

EventId = Annotated[str, StringConstraints(pattern=r"^ev_[a-z0-9]{6}$")]
TaskId = Annotated[str, StringConstraints(pattern=r"^tk_[a-z0-9]{6}$")]
NoteId = Annotated[str, StringConstraints(pattern=r"^nt_[a-z0-9]{6}$")]
ContactId = Annotated[str, StringConstraints(pattern=r"^ct_[a-z0-9]{6}$")]
InviteId = Annotated[str, StringConstraints(pattern=r"^iv_[a-z0-9]{6}$")]
LinkedId = Annotated[str, StringConstraints(pattern=r"^(ev|tk|ct)_[a-z0-9]{6}$")]

Priority = Literal["low", "medium", "high"]


class Record(BaseModel):
    model_config = ConfigDict(extra="forbid", validate_assignment=True)


class Interval(Record):
    start: AwareDatetime
    end: AwareDatetime


class Event(Record):
    id: EventId
    title: str
    start: AwareDatetime
    end: AwareDatetime
    attendees: list[ContactId] = Field(default_factory=list)
    location: str | None = None
    description: str | None = None
    status: Literal["confirmed", "cancelled"] = "confirmed"


class Task(Record):
    id: TaskId
    title: str
    due: date | None = None
    priority: Priority = "medium"
    project: str | None = None
    status: Literal["open", "completed"] = "open"
    completed_at: AwareDatetime | None = None


class Note(Record):
    id: NoteId
    title: str
    body: str
    linked_id: LinkedId | None = None
    created_at: AwareDatetime


class Contact(Record):
    """A person in the address book. `busy` is their free/busy information, used by
    find_free_slots; the user's own busy time comes from their events."""

    id: ContactId
    name: str
    email: str
    phone: str | None = None
    company: str | None = None
    notes: str | None = None
    busy: list[Interval] = Field(default_factory=list)


class Invite(Record):
    """An invitation email that was sent: the outward-facing effect of send_invite."""

    id: InviteId
    event_id: EventId
    contact_id: ContactId
    sent_at: AwareDatetime


class WorkingHours(Record):
    start: time = time(9, 0)
    end: time = time(18, 0)
    weekdays: list[int] = Field(default_factory=lambda: [0, 1, 2, 3, 4])  # Monday = 0


class PlannerState(Record):
    """Everything the simulator knows. `now` is fixed for a case: the clock does not advance."""

    now: AwareDatetime
    timezone: str
    working_hours: WorkingHours = Field(default_factory=WorkingHours)
    events: dict[EventId, Event] = Field(default_factory=dict)
    tasks: dict[TaskId, Task] = Field(default_factory=dict)
    notes: dict[NoteId, Note] = Field(default_factory=dict)
    contacts: dict[ContactId, Contact] = Field(default_factory=dict)
    invites: dict[InviteId, Invite] = Field(default_factory=dict)
    # Seed and counter for deterministic IDs of newly created records.
    id_seed: int = 0
    id_counter: int = 0

    @field_validator("timezone")
    @classmethod
    def _valid_timezone(cls, v: str) -> str:
        ZoneInfo(v)  # raises for unknown zones
        return v

    @property
    def tz(self) -> ZoneInfo:
        return ZoneInfo(self.timezone)

    def local(self, dt: datetime) -> datetime:
        """A date-time in the user's time zone."""
        return dt.astimezone(self.tz)

    def today(self) -> date:
        return self.local(self.now).date()


COLLECTIONS: tuple[str, ...] = ("events", "tasks", "notes", "contacts", "invites")
