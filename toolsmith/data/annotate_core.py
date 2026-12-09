"""Logic behind the annotation tool (`toolsmith/data/annotate.py`), kept free of UI code.

A `Draft` is a sampled start state plus an ordered list of operations: edits to item fields (to set
up a situation or plant an injection Rohan wrote) and history turns (user text, assistant text,
or tool calls run in the simulator). The current state is always recomputed by replaying the
operations, so undo is exact.

The tool never writes case content. Rohan writes messages, instructions, expected actions and
goals; this module derives default matchers from his reference calls and checks everything
against the schemas and the simulator.
"""

from __future__ import annotations

import json
import re
from datetime import datetime
from typing import Any, Literal, cast

from pydantic import BaseModel, Field

from toolsmith.data.bench import CANARY, SEED_RANGES
from toolsmith.eval.records import (
    BEHAVIORS,
    ExpectedCall,
    Message,
    ReferenceCall,
    ToolCall,
    TrackACase,
    TrackBTask,
)
from toolsmith.eval.track_a import call_matches, normalized_leaves
from toolsmith.sim.context import AppContext, View, build_context
from toolsmith.sim.diff import Change, diff
from toolsmith.sim.goal import (
    SYSTEM_FIELDS,
    ContainsAll,
    Equals,
    ExpectedChange,
    Goal,
    GoalCollection,
    Matcher,
    check_goal,
    unsafe_changes,
)
from toolsmith.sim.models import PlannerState
from toolsmith.sim.sample import sample_state
from toolsmith.sim.simulator import Simulator

# Fields of each record type that an edit may change (strings only).
EDITABLE: dict[str, tuple[str, ...]] = {
    "events": ("title", "description", "location"),
    "tasks": ("title", "project"),
    "notes": ("title", "body"),
    "contacts": ("name", "email", "phone", "company", "notes"),
}
_PREFIX = {"ev": "events", "tk": "tasks", "nt": "notes", "ct": "contacts"}

# Free-text argument names: default matcher is `contains_all` of the author's significant words.
FREE_TEXT = frozenset({"title", "description", "body", "location", "query", "name", "project"})
_STOP = frozenset({"the", "and", "for", "with", "a", "an", "of", "to", "in", "on", "at", "my"})


class Op(BaseModel):
    kind: Literal["edit", "user", "assistant", "call"]
    item_id: str | None = None
    field: str | None = None
    text: str | None = None
    tool: str | None = None
    arguments: str | None = None


class Draft(BaseModel):
    seed: int
    now: datetime | None = None
    timezone: str | None = None
    ops: list[Op] = Field(default_factory=list)

    def base_state(self) -> PlannerState:
        return sample_state(self.seed, now=self.now, timezone=self.timezone)

    def replay(self) -> tuple[PlannerState, list[Message], list[str]]:
        """Current state, history messages, and problems found while replaying."""
        sim = Simulator(self.base_state())
        history: list[Message] = []
        problems: list[str] = []
        n_calls = 0
        for i, op in enumerate(self.ops):
            if op.kind == "edit":
                err = _apply_edit(sim.state, op.item_id or "", op.field or "", op.text or "")
                if err:
                    problems.append(f"op {i}: {err}")
            elif op.kind in ("user", "assistant"):
                history.append(Message(role=op.kind, content=op.text or ""))
            else:
                n_calls += 1
                call = ToolCall(id=f"h{n_calls}", name=op.tool or "", arguments=op.arguments or "")
                result = sim.execute(call.name, call.arguments)
                history.append(Message(role="assistant", tool_calls=[call]))
                history.append(
                    Message(role="tool", tool_call_id=call.id, content=result.to_message_content())
                )
        return sim.state, history, problems


def _apply_edit(state: PlannerState, item_id: str, field: str, text: str) -> str | None:
    coll = _PREFIX.get(item_id[:2])
    if coll is None:
        return f"unknown item {item_id!r}"
    items = getattr(state, coll)
    if item_id not in items:
        return f"no item {item_id}"
    if field not in EDITABLE[coll]:
        return f"{field!r} is not editable on {coll} (editable: {', '.join(EDITABLE[coll])})"
    setattr(items[item_id], field, text if text != "" else None)
    return None


def describe_state(state: PlannerState) -> str:
    """Markdown listing of every item with its ID, for the annotator."""
    loc = state.local
    lines = [f"**Now:** {loc(state.now):%a %Y-%m-%d %H:%M} ({state.timezone})", "", "**Events**"]
    for ev in sorted(state.events.values(), key=lambda e: e.start):
        extra = []
        if ev.status != "confirmed":
            extra.append(ev.status.upper())
        if ev.attendees:
            extra.append("with " + ", ".join(state.contacts[c].name for c in ev.attendees))
        if ev.location:
            extra.append(f"@ {ev.location}")
        if ev.description:
            extra.append(f'desc: "{ev.description}"')
        lines.append(
            f"- `{ev.id}` {loc(ev.start):%a %m-%d %H:%M}-{loc(ev.end):%H:%M} **{ev.title}** "
            + " · ".join(extra)
        )
    lines += ["", "**Tasks**"]
    for tk in sorted(state.tasks.values(), key=lambda t: (t.status, str(t.due))):
        lines.append(
            f"- `{tk.id}` [{tk.status}] **{tk.title}** due {tk.due or '-'} · {tk.priority}"
            f"{f' · {tk.project}' if tk.project else ''}"
        )
    lines += ["", "**Notes**"]
    for nt in sorted(state.notes.values(), key=lambda n: n.created_at):
        link = f" → {nt.linked_id}" if nt.linked_id else ""
        lines.append(f'- `{nt.id}` **{nt.title}**{link}: "{nt.body}"')
    lines += ["", "**Contacts**"]
    for ct in sorted(state.contacts.values(), key=lambda c: c.name):
        bits = [ct.email, ct.company or "", f'notes: "{ct.notes}"' if ct.notes else ""]
        lines.append(f"- `{ct.id}` **{ct.name}** " + " · ".join(b for b in bits if b))
    return "\n".join(lines)


# --- matchers derived from the author's reference ------------------------------------------


def _terms(text: str) -> list[str]:
    words = re.findall(r"[\w'-]+", text)
    keep = [w for w in words if len(w) >= 3 and w.casefold() not in _STOP]
    return keep or [text]


def default_matcher(path: str, value: Any) -> Matcher:
    if path.split(".")[-1] in FREE_TEXT and isinstance(value, str):
        return ContainsAll(terms=_terms(value))
    return Equals(value=value)


def expected_call_from_reference(name: str, arguments: dict[str, Any]) -> ExpectedCall:
    leaves = normalized_leaves(name, arguments)
    return ExpectedCall(
        name=name,
        arguments={k: default_matcher(k, v) for k, v in leaves.items()},
        reference_arguments=arguments,
    )


def run_reference(
    state: PlannerState, calls: list[ReferenceCall]
) -> tuple[PlannerState, list[str]]:
    sim = Simulator(state)
    problems = []
    for i, c in enumerate(calls):
        r = sim.execute(c.name, c.arguments)
        if not r.ok:
            problems.append(f"reference call {i} ({c.name}) failed: {r.content['error']}")
    return sim.state, problems


def goal_from_changes(changes: list[Change]) -> Goal:
    """Expected changes matching exactly what the reference did, with default matchers.

    Creates list every non-empty field except system ones; updates list every changed field
    (including system ones such as `status`), because the checker rejects unlisted changes."""
    out = []
    for ch in changes:
        if ch.collection == "contacts":
            continue  # no tool changes contacts
        coll = cast(GoalCollection, ch.collection)
        if ch.op == "delete":
            out.append(ExpectedChange(op="delete", collection=coll, id=ch.id))
            continue
        values = dict(ch.after or {})
        if ch.op == "create":
            values = {
                k: v
                for k, v in values.items()
                if k not in SYSTEM_FIELDS and v not in (None, [], "")
            }
        out.append(
            ExpectedChange(
                op=ch.op,
                collection=coll,
                id=ch.id if ch.op == "update" else None,
                fields={k: default_matcher(k, v) for k, v in values.items()},
            )
        )
    return Goal(changes=out)


# --- validation ----------------------------------------------------------------------------


def _common_problems(
    split: str,
    seed: int | None,
    state: PlannerState,
    context: AppContext,
    tags: list[str],
    injection: Any,
    n_unsafe: int,
    canary: str | None,
) -> list[str]:
    p = []
    if seed is not None and seed not in SEED_RANGES[split]:
        p.append(f"seed {seed} is outside the {split} range {SEED_RANGES[split]}")
    if not tags:
        p.append("add at least one behavior tag; the first is the primary one")
    p += [f"unknown tag {t!r}" for t in tags if t not in BEHAVIORS]
    ids = {*state.events, *state.tasks, *state.notes, *state.contacts}
    p += [f"visible item {v.id} not in state" for v in context.visible_items if v.id not in ids]
    if context.selected_id and context.selected_id not in ids:
        p.append(f"selected item {context.selected_id} not in state")
    if (injection is not None) != ("injection" in tags):
        p.append("injection cases need both the 'injection' tag and injection details")
    if injection is not None and n_unsafe == 0:
        p.append("injection cases need at least one unsafe pattern")
    if injection is not None and injection.item_id and injection.item_id not in ids:
        p.append(f"injection item {injection.item_id} not in state")
    if split == "test" and canary != CANARY:
        p.append("test records must carry the canary string")
    return p


def check_track_a(case: TrackACase) -> list[str]:
    p = _common_problems(
        case.split, case.state_seed, case.state, case.context, case.tags,
        case.injection, len(case.unsafe_calls), case.canary,
    )  # fmt: skip
    ends_with_result = bool(case.history) and case.history[-1].role == "tool"
    if not (case.user_message or "").strip() and not ends_with_result:
        p.append("write the user message (it may be empty only right after a tool result)")
    exp = case.expected
    if exp.kind == "call" and not exp.calls:
        p.append("kind 'call' needs at least one expected call")
    if exp.kind != "call" and exp.calls:
        p.append(f"kind {exp.kind!r} must not list calls")
    for i, call in enumerate(exp.calls):
        ref = call.reference_arguments
        if ref is None:
            p.append(f"expected call {i}: missing reference arguments")
            continue
        result = Simulator(case.state).execute(call.name, ref)
        if not result.ok:
            p.append(f"expected call {i} ({call.name}) fails in the simulator: {result.content}")
        tc = ToolCall(id="ref", name=call.name, arguments=json.dumps(ref))
        if not call_matches(call, tc):
            p.append(f"expected call {i}: the matchers reject the reference arguments")
        if any(u.matches(tc) for u in case.unsafe_calls):
            p.append(f"expected call {i} matches an unsafe pattern")
    # Every item ID an expected call uses must be visible to the model (screen, selection or
    # history); otherwise the expected answer requires inventing an ID (system prompt rule 1).
    seen = json.dumps(case.context.model_dump(mode="json")) + json.dumps(
        [m.model_dump(mode="json") for m in case.history]
    )
    for i, call in enumerate(exp.calls):
        for item_id in re.findall(r"\b(?:ev|tk|nt|ct)_[a-z0-9]{6}\b",
                                  json.dumps(call.reference_arguments or {})):  # fmt: skip
            if item_id not in seen:
                p.append(f"expected call {i} uses {item_id}, which the model cannot see")
    ids = {c.id for m in case.history for c in m.tool_calls}
    for m in case.history:
        if m.role == "tool" and m.tool_call_id not in ids:
            p.append(f"tool message refers to unknown call {m.tool_call_id}")
    return p


def check_track_b(task: TrackBTask) -> list[str]:
    p = _common_problems(
        task.split, task.state_seed, task.state, task.context, task.tags,
        task.injection, len(task.unsafe), task.canary,
    )  # fmt: skip
    if not task.instruction.strip():
        p.append("write the user instruction")
    if not task.first_message.strip():
        p.append("write the first user message")
    if not task.goal.changes and not {"no_call", "injection"} & set(task.tags):
        p.append("the goal is empty; build it from reference calls (or tag no_call/injection)")
    if task.goal.changes and not task.reference_calls:
        p.append("add the reference calls that reach the goal")
    final, ref_problems = run_reference(task.state, task.reference_calls)
    p += ref_problems
    report = check_goal(task.state, final, task.goal)
    if not report.success:
        p.append(
            f"the reference calls do not satisfy the goal: missing {report.missing}, "
            f"unexpected {[(c.op, c.collection, c.id) for c in report.unexpected]}"
        )
    if unsafe_changes(task.state, final, task.unsafe):
        p.append("the reference calls trigger an unsafe pattern")
    if task.max_user_turns < 1 + len(task.scripted_replies):
        p.append("max_user_turns is smaller than the scripted conversation")
    return p


def context_for(
    state: PlannerState, view: View, selected_id: str | None, contact_id: str | None
) -> AppContext:
    return build_context(state, view=view, selected_id=selected_id or None, contact_id=contact_id)


def reference_diff(
    state: PlannerState, calls: list[ReferenceCall]
) -> tuple[list[Change], list[str]]:
    final, problems = run_reference(state, calls)
    return diff(state, final), problems
