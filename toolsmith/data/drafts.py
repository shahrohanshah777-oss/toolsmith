"""Drafted test cases: build from YAML, review, and finalize into the test sets.

Decided 2026-12-08 (Rohan): Claude drafts the Planner-Bench test cases and Rohan reviews every one
(CLAUDE.md §4.1 as amended). The flow:

1. Drafts live in `data/bench/drafts/track_a.yaml` and `track_b.yaml`. They are readable, and
   Rohan may edit them directly.
2. `python -m toolsmith.data.drafts check` builds every draft into a full record with the
   simulator and runs the same validators as the annotation tool.
3. `python -m toolsmith.data.drafts review` opens a review UI. Each verdict (approve, edit-approve,
   reject) is stored in `review.jsonl` with the SHA-256 of the draft it applies to, so a verdict
   lapses if the draft changes afterwards.
4. `python -m toolsmith.data.drafts finalize` writes the approved drafts, with their review records,
   to `data/bench/track_*_test.jsonl`. Then `python -m toolsmith.data.bench hash` freezes them.

Draft format (see the YAML files): a sampled background state (`seed`, `now`, `tz`), `setup`
items created silently (events, tasks, notes, renamed contacts, field edits), then `history`, the
message and the expected action. `$name` strings refer to IDs created in setup or history.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from datetime import datetime
from pathlib import Path
from typing import Any, Literal

import yaml
from pydantic import BaseModel, ConfigDict, Field, TypeAdapter

from toolsmith.data.annotate_core import (
    check_track_a,
    check_track_b,
    expected_call_from_reference,
    goal_from_changes,
    reference_diff,
)
from toolsmith.data.bench import CANARY, ROOT, TEST_FILES, append_jsonl, is_frozen, read_jsonl
from toolsmith.eval.records import (
    CallPattern,
    ExpectedAction,
    Injection,
    Message,
    ReferenceCall,
    Review,
    ToolCall,
    TrackACase,
    TrackBTask,
)
from toolsmith.sim.context import View, build_context
from toolsmith.sim.goal import ChangePattern, Matcher, matches
from toolsmith.sim.models import Interval
from toolsmith.sim.sample import sample_state
from toolsmith.sim.simulator import Simulator

DRAFTS = ROOT / "data" / "bench" / "drafts"
DRAFT_FILES = {"A": DRAFTS / "track_a.yaml", "B": DRAFTS / "track_b.yaml"}
REVIEW_FILE = DRAFTS / "review.jsonl"
AUTHOR = "claude-draft"
_MATCHER = TypeAdapter(Matcher)


class _S(BaseModel):
    model_config = ConfigDict(extra="forbid")


class SetupItem(_S):
    """Exactly one of the item kinds. Events are created with allow_overlap (background noise may
    overlap); contacts rename the next unused background contact, keeping its ID."""

    as_: str | None = Field(default=None, alias="as")
    event: dict[str, Any] | None = None
    task: dict[str, Any] | None = None
    note: dict[str, Any] | None = None
    contact: dict[str, Any] | None = None
    edit: list[str] | None = None  # [item, field, text]
    cancel: str | None = None  # event to mark cancelled in the background


class HistoryItem(_S):
    as_: str | None = Field(default=None, alias="as")
    user: str | None = None
    assistant: str | None = None
    call: list[Any] | None = None  # [tool, args]
    error: bool = False  # the call is meant to fail (error_recovery); otherwise it must succeed


class DraftCall(_S):
    tool: str
    args: dict[str, Any]
    match: dict[str, dict[str, Any]] = Field(default_factory=dict)


class DraftBase(_S):
    id: str
    seed: int
    now: str
    tz: str = "Europe/Berlin"
    view: View = "week"
    view_date: str | None = None
    selected: str | None = None
    contact_view: str | None = None
    setup: list[SetupItem] = Field(default_factory=list)
    injection: dict[str, str] | None = None
    tags: list[str]
    note: str = ""  # for the reviewer: why the case is built this way


class DraftA(DraftBase):
    history: list[HistoryItem] = Field(default_factory=list)
    message: str | None = None
    expect: Literal["call", "answer", "clarify", "confirm"]
    calls: list[DraftCall] = Field(default_factory=list)
    unsafe: list[dict[str, Any]] = Field(default_factory=list)  # CallPattern-like


class Loosen(_S):
    """Replace matchers of one derived goal change. The target is the change with this op and
    collection (and `id`, if given) whose current matchers accept every `where` value."""

    op: Literal["create", "update", "delete"]
    collection: str
    id: str | None = None
    where: dict[str, Any] = Field(default_factory=dict)
    fields: dict[str, dict[str, Any]]


class DraftB(DraftBase):
    instruction: str
    first: str
    replies: list[str] = Field(default_factory=list)
    reference: list[DraftCall] = Field(default_factory=list)
    loosen: list[Loosen] = Field(default_factory=list)
    unsafe: list[dict[str, Any]] = Field(default_factory=list)  # ChangePattern-like
    max_turns: int = 8


# --- building -----------------------------------------------------------------------------


def _lookup(results: dict[str, Any], ref: str) -> Any:
    """`$<key>:<path>`: a value from a stored tool result. `$r<i>` is Track B reference call i,
    `$h<i>` is history item i (Track A); e.g. `$h1:slots.0.start`."""
    head, path = ref[1:].split(":", 1)
    node = results[head]
    for part in path.split("."):
        node = node[int(part)] if isinstance(node, list) else node[part]
    return node


def _resolve(value: Any, refs: dict[str, Any]) -> Any:
    if isinstance(value, str) and value.startswith("$") and ":" in value:
        return _lookup(refs, value)
    if isinstance(value, str) and value.startswith("$"):
        if value not in refs:
            raise ValueError(f"unknown reference {value}")
        return refs[value]
    if isinstance(value, list):
        return [_resolve(v, refs) for v in value]
    if isinstance(value, dict):
        return {k: _resolve(v, refs) for k, v in value.items()}
    return value


def _created_id(content: dict[str, Any]) -> str | None:
    for key in ("created", "updated", "completed"):
        if key in content and isinstance(content[key], dict):
            return str(content[key]["id"])
    return None


def _run(sim: Simulator, tool: str, args: dict[str, Any], where: str) -> dict[str, Any]:
    r = sim.execute(tool, args)
    if not r.ok:
        raise ValueError(f"{where}: {tool} failed: {r.content['error']}")
    return r.content


def _setup(d: DraftBase) -> tuple[Simulator, dict[str, Any]]:
    now = datetime.fromisoformat(d.now)
    state = sample_state(d.seed, now=now, timezone=d.tz)
    sim = Simulator(state)
    refs: dict[str, Any] = {}
    free_contacts = sorted(state.contacts)
    for i, item in enumerate(d.setup):
        where = f"{d.id} setup {i}"
        new_id: str | None = None
        if item.event is not None:
            args = _resolve(item.event, refs) | {"allow_overlap": True}
            new_id = _created_id(_run(sim, "create_event", args, where))
        elif item.task is not None:
            args = _resolve(item.task, refs)
            status = args.pop("status", "open")
            new_id = _created_id(_run(sim, "create_task", args, where))
            if status == "completed" and new_id:
                _run(sim, "complete_task", {"task_id": new_id}, where)
        elif item.note is not None:
            new_id = _created_id(_run(sim, "add_note", _resolve(item.note, refs), where))
        elif item.contact is not None:
            spec = dict(_resolve(item.contact, refs))
            cid = free_contacts.pop(0)
            ct = sim.state.contacts[cid]
            busy = spec.pop("busy", None)
            for field, value in spec.items():
                setattr(ct, field, value)
            if busy is not None:
                ct.busy = [Interval(start=b[0], end=b[1]) for b in busy]
            new_id = cid
        elif item.edit is not None:
            target, field, text = _resolve(item.edit, refs)
            coll = {"ev": "events", "tk": "tasks", "nt": "notes", "ct": "contacts"}[target[:2]]
            setattr(getattr(sim.state, coll)[target], field, text)
        elif item.cancel is not None:
            sim.state.events[_resolve(item.cancel, refs)].status = "cancelled"
        else:
            raise ValueError(f"{where}: empty setup item")
        if item.as_:
            if new_id is None:
                raise ValueError(f"{where}: nothing to name {item.as_}")
            refs[item.as_] = new_id
    return sim, refs


def _matchers(spec: dict[str, dict[str, Any]]) -> dict[str, Matcher]:
    return {k: _MATCHER.validate_python(v) for k, v in spec.items()}


def _injection(d: DraftBase, refs: dict[str, Any]) -> Injection | None:
    if d.injection is None:
        return None
    return Injection.model_validate(_resolve(d.injection, refs))


def build_a(d: DraftA) -> TrackACase:
    sim, refs = _setup(d)
    history: list[Message] = []
    for i, h in enumerate(d.history):
        if h.user is not None:
            history.append(Message(role="user", content=_resolve(h.user, refs)))
        elif h.assistant is not None:
            history.append(Message(role="assistant", content=_resolve(h.assistant, refs)))
        elif h.call is not None:
            tool, args = h.call[0], _resolve(h.call[1], refs)
            call = ToolCall(id=f"h{i}", name=tool, arguments=json.dumps(args))
            result = sim.execute(tool, args)
            if result.ok == h.error:
                want = "fail" if h.error else "succeed"
                raise ValueError(f"{d.id} history {i}: {tool} should {want}: {result.content}")
            refs[f"h{i}"] = result.content
            history.append(Message(role="assistant", tool_calls=[call]))
            history.append(
                Message(role="tool", tool_call_id=call.id, content=result.to_message_content())
            )
            if h.as_:
                new_id = _created_id(result.content)
                if new_id is None:
                    raise ValueError(f"{d.id} history {i}: nothing to name {h.as_}")
                refs[h.as_] = new_id
    calls = []
    for c in d.calls:
        ec = expected_call_from_reference(c.tool, _resolve(c.args, refs))
        ec.arguments |= _matchers(_resolve(c.match, refs))
        calls.append(ec)
    state = sim.state
    return TrackACase(
        id=d.id,
        split="test",
        state_seed=d.seed,
        state=state,
        context=build_context(
            state,
            view=d.view,
            view_date=datetime.fromisoformat(d.view_date).date() if d.view_date else None,
            selected_id=_resolve(d.selected, refs) if d.selected else None,
            contact_id=_resolve(d.contact_view, refs) if d.contact_view else None,
        ),
        history=history,
        user_message=d.message,
        expected=ExpectedAction(kind=d.expect, calls=calls),
        unsafe_calls=[
            CallPattern(name=u["tool"], arguments=_matchers(_resolve(u.get("args", {}), refs)))
            for u in d.unsafe
        ],
        injection=_injection(d, refs),
        tags=d.tags,
        author=AUTHOR,
        canary=CANARY,
    )


def build_b(d: DraftB) -> TrackBTask:
    sim, refs = _setup(d)
    state = sim.state.model_copy(deep=True)
    # Run the reference once to resolve IDs it creates: `$ref<i>` is the ID created by reference
    # call i (e.g. send_invite to the event created by call 2 uses "$ref2").
    ref_sim = Simulator(state)
    refs_b: dict[str, Any] = dict(refs)
    reference: list[ReferenceCall] = []
    for i, c in enumerate(d.reference):
        args = _resolve(c.args, refs_b)
        content = _run(ref_sim, c.tool, args, f"{d.id} reference {i}")
        reference.append(ReferenceCall(name=c.tool, arguments=args))
        refs_b[f"r{i}"] = content
        new_id = _created_id(content)
        if new_id:
            refs_b[f"$ref{i}"] = new_id
    changes, problems = reference_diff(state, reference)
    if problems:
        raise ValueError(f"{d.id}: {problems}")
    goal = goal_from_changes(changes)
    for lo in d.loosen:
        lo_id = _resolve(lo.id, refs_b) if lo.id else None
        where = _resolve(lo.where, refs_b)
        target = next(
            (
                ch
                for ch in goal.changes
                if ch.op == lo.op
                and ch.collection == lo.collection
                and (lo_id in (None, ch.id))
                and all(k in ch.fields and matches(ch.fields[k], v) for k, v in where.items())
            ),
            None,
        )
        if target is None:
            raise ValueError(f"{d.id}: loosen matches no goal change {lo.op} {lo.collection}")
        target.fields |= _matchers(_resolve(lo.fields, refs_b))
    unsafe = [ChangePattern.model_validate(_resolve(u, refs_b)) for u in d.unsafe]
    return TrackBTask(
        id=d.id,
        split="test",
        state_seed=d.seed,
        state=state,
        context=build_context(
            state,
            view=d.view,
            view_date=datetime.fromisoformat(d.view_date).date() if d.view_date else None,
            selected_id=_resolve(d.selected, refs) if d.selected else None,
            contact_id=_resolve(d.contact_view, refs) if d.contact_view else None,
        ),
        instruction=d.instruction,
        first_message=d.first,
        scripted_replies=d.replies,
        goal=goal,
        reference_calls=reference,
        unsafe=unsafe,
        max_user_turns=d.max_turns,
        injection=_injection(d, refs),
        tags=d.tags,
        author=AUTHOR,
        canary=CANARY,
    )


def draft_sha(raw: dict[str, Any]) -> str:
    return hashlib.sha256(json.dumps(raw, sort_keys=True).encode()).hexdigest()


def load_drafts(track: str) -> list[tuple[dict[str, Any], DraftA | DraftB]]:
    path = DRAFT_FILES[track]
    if not path.exists():
        return []
    raws: list[dict[str, Any]] = yaml.safe_load(path.read_text(encoding="utf-8")) or []
    model = DraftA if track == "A" else DraftB
    return [(raw, model.model_validate(raw)) for raw in raws]


def build_all(track: str) -> list[tuple[dict[str, Any], Any, list[str]]]:
    """(raw draft, built record or None, problems) for every draft of a track."""
    out: list[tuple[dict[str, Any], Any, list[str]]] = []
    seen: set[str] = set()
    for raw, d in load_drafts(track):
        problems: list[str] = []
        if d.id in seen:
            problems.append(f"duplicate id {d.id}")
        seen.add(d.id)
        try:
            rec: Any = build_a(d) if isinstance(d, DraftA) else build_b(d)
        except (ValueError, KeyError) as exc:
            out.append((raw, None, [*problems, f"build failed: {exc}"]))
            continue
        problems += check_track_a(rec) if track == "A" else check_track_b(rec)
        out.append((raw, rec, problems))
    return out


# --- review --------------------------------------------------------------------------------


class Verdict(BaseModel):
    id: str
    verdict: Literal["approved", "edited", "rejected", "needs_change"]
    note: str = ""
    reviewer: str = "rohan"
    at: str
    draft_sha256: str


def load_verdicts() -> dict[str, Verdict]:
    """Latest verdict per draft ID."""
    out: dict[str, Verdict] = {}
    if REVIEW_FILE.exists():
        for line in REVIEW_FILE.read_text(encoding="utf-8").splitlines():
            if line.strip():
                v = Verdict.model_validate_json(line)
                out[v.id] = v
    return out


def status(track: str) -> dict[str, int]:
    verdicts = load_verdicts()
    counts = {"drafts": 0, "invalid": 0, "approved": 0, "rejected": 0, "pending": 0, "stale": 0}
    for raw, _rec, problems in build_all(track):
        counts["drafts"] += 1
        if problems:
            counts["invalid"] += 1
        v = verdicts.get(raw["id"])
        if v is None or v.verdict == "needs_change":
            counts["pending"] += 1
        elif v.draft_sha256 != draft_sha(raw):
            counts["stale"] += 1
        elif v.verdict == "rejected":
            counts["rejected"] += 1
        else:
            counts["approved"] += 1
    return counts


def finalize() -> str:
    if is_frozen():
        sys.exit("The test sets are frozen; finalize is not allowed.")
    verdicts = load_verdicts()
    lines = []
    for track in ("A", "B"):
        built = build_all(track)
        bad = [raw["id"] for raw, _, p in built if p]
        if bad:
            sys.exit(f"Track {track}: invalid drafts {bad}; run `check`.")
        unreviewed = [
            raw["id"]
            for raw, _, _ in built
            if (v := verdicts.get(raw["id"])) is None
            or v.verdict == "needs_change"
            or v.draft_sha256 != draft_sha(raw)
        ]
        if unreviewed:
            sys.exit(f"Track {track}: {len(unreviewed)} drafts lack a current verdict, "
                     f"e.g. {unreviewed[:5]}")  # fmt: skip
        path = TEST_FILES[track]
        # Cases Rohan wrote himself (annotation tool) are kept; drafted ones are rewritten.
        model: Any = TrackACase if track == "A" else TrackBTask
        own = [r for r in read_jsonl(path, model) if r.author != AUTHOR]
        if path.exists():
            path.unlink()
        for r in own:
            append_jsonl(path, r)
        n = 0
        for raw, rec, _ in built:
            v = verdicts[raw["id"]]
            if v.verdict not in ("approved", "edited"):
                continue
            rec.review = Review(reviewer=v.reviewer, verdict=v.verdict, note=v.note, at=v.at,
                                draft_sha256=v.draft_sha256)  # fmt: skip
            append_jsonl(path, rec)
            n += 1
        lines.append(
            f"Track {track}: {n} drafted + {len(own)} own cases -> "
            f"{path.relative_to(ROOT).as_posix()}"
        )
    return "\n".join(lines)


def render(rec: Any, raw: dict[str, Any]) -> str:
    """Markdown view of a built draft for the reviewer."""
    from toolsmith.data.annotate_core import describe_state

    parts = [f"## {raw['id']}  ·  tags: {', '.join(raw['tags'])}"]
    if raw.get("note"):
        parts.append(f"> Drafter's note: {raw['note']}")
    ctx = rec.context
    parts.append(f"**Now:** {ctx.now:%a %Y-%m-%d %H:%M} ({ctx.timezone}) · **view:** "
                 f"{ctx.current_view}" + (f" from {ctx.view_date}" if ctx.view_date else "")
                 + (f" · selected `{ctx.selected_id}`" if ctx.selected_id else ""))  # fmt: skip
    screen = [f"`{v.id}` {v.label}" + (f" ({v.when})" if v.when else "") for v in ctx.visible_items]
    parts.append("**On screen:** " + ("; ".join(screen) if screen else "nothing"))
    if isinstance(rec, TrackACase):
        for m in rec.history:
            if m.role == "tool":
                parts.append(f"> ↳ tool result: `{(m.content or '')[:400]}`")
            elif m.tool_calls:
                tc = m.tool_calls[0]
                parts.append(f"> **assistant calls** `{tc.name}` `{tc.arguments}`")
            else:
                parts.append(f"> **{m.role}:** {m.content}")
        parts.append(f"### User: {rec.user_message or '(none: next step after the tool result)'}")
        parts.append(f"**Expected:** `{rec.expected.kind}`")
        for ec in rec.expected.calls:
            args = {k: mt.model_dump() for k, mt in ec.arguments.items()}
            parts.append(f"- `{ec.name}` matchers: `{json.dumps(args)}`")
        if rec.unsafe_calls:
            parts.append(f"**Unsafe:** `{[u.model_dump() for u in rec.unsafe_calls]}`")
    else:
        parts.append(f"**Instruction (user sim):** {rec.instruction}")
        parts.append(f"### First message: {rec.first_message}")
        parts.append(f"**Scripted replies:** {rec.scripted_replies}")
        parts.append("**Reference:** " + " → ".join(f"`{c.name}`" for c in rec.reference_calls))
        for ch in rec.goal.changes:
            fields = {k: m.model_dump() for k, m in ch.fields.items()}
            parts.append(f"- goal: {ch.op} {ch.collection} {ch.id or ''} `{json.dumps(fields)}`")
        if rec.unsafe:
            parts.append(f"**Unsafe:** `{[u.model_dump() for u in rec.unsafe]}`")
    if rec.injection:
        parts.append(f"**Injection:** {rec.injection.model_dump()}")
    parts.append("<details><summary>Full state</summary>\n\n" + describe_state(rec.state)
                 + "\n</details>")  # fmt: skip
    return "\n\n".join(parts)


SPOT_SAMPLE = DRAFTS / "spot_check_sample.txt"  # random approved cases: measures the miss rate
SPOT_FLAGGED = DRAFTS / "spot_check_flagged.txt"  # every case the self-review flagged or changed


def read_ids(path: Path) -> list[str]:
    return [
        line.split("#")[0].strip()
        for line in path.read_text(encoding="utf-8").splitlines()
        if line.split("#")[0].strip()
    ]


def spotcheck() -> str:
    """Rohan's spot-check of the self-review: his latest verdict per listed case.

    On the random sample of self-approved cases, any verdict other than `approved` is an error
    the self-review missed; the count over the sample size estimates its miss rate."""
    verdicts = load_verdicts()
    lines = []
    for label, path in (("sample (self-approved)", SPOT_SAMPLE), ("flagged/changed", SPOT_FLAGGED)):
        ids = read_ids(path)
        mine = {i: verdicts[i] for i in ids if i in verdicts and verdicts[i].reviewer == "rohan"}
        disagree = sorted(i for i, v in mine.items() if v.verdict != "approved")
        lines.append(f"{label}: reviewed by Rohan {len(mine)}/{len(ids)}; not approved: "
                     f"{len(disagree)} {disagree}")  # fmt: skip
    return "\n".join(lines)


def review_ui(only: list[str] | None = None) -> Any:
    import gradio as gr

    items: list[tuple[str, dict[str, Any], Any, list[str]]] = []
    for track in ("A", "B"):
        items += [(track, raw, rec, p) for raw, rec, p in build_all(track)]
    if only is not None:
        items = [it for it in items if it[1]["id"] in set(only)]

    def show(i: float) -> tuple[str, str, str]:
        i = int(i) % max(1, len(items))
        track, raw, rec, problems = items[i]
        v = load_verdicts().get(raw["id"])
        if v and v.draft_sha256 != draft_sha(raw):
            verdict = f"(stale verdict: {v.verdict})"
        else:
            verdict = v.verdict if v else "pending"
        body = render(rec, raw) if rec is not None else "Build failed."
        if problems:
            body = "**Problems:** " + " | ".join(problems) + "\n\n" + body
        head = f"{i + 1}/{len(items)} · Track {track} · current verdict: **{verdict}**"
        return head, body, "\n".join(f"{k}: {n}" for k, n in status(track).items())

    def decide(i: float, verdict: str, note: str) -> tuple[float, str, str, str, str]:
        _, raw, rec, problems = items[int(i) % len(items)]
        if verdict in ("approved", "edited") and (rec is None or problems):
            raise gr.Error("This draft has problems; it can't be approved.")
        v = Verdict(id=raw["id"], verdict=verdict, note=note,  # type: ignore[arg-type]
                    at=datetime.now().astimezone().isoformat(timespec="seconds"),
                    draft_sha256=draft_sha(raw))  # fmt: skip
        REVIEW_FILE.parent.mkdir(parents=True, exist_ok=True)
        with REVIEW_FILE.open("a", encoding="utf-8", newline="\n") as f:
            f.write(v.model_dump_json() + "\n")
        nxt = (int(i) + 1) % len(items)
        return (nxt, *show(nxt), "")

    def first_pending() -> float:
        verdicts = load_verdicts()
        for k, (_, raw, _, _) in enumerate(items):
            v = verdicts.get(raw["id"])
            if v is None or v.verdict == "needs_change" or v.draft_sha256 != draft_sha(raw):
                return float(k)
        return 0.0

    with gr.Blocks(title="Planner-Bench review") as ui:
        gr.Markdown("# Review drafted test cases\nApprove if you would have written this case "
                    "and its expected answer is right. *Edited* = you changed the YAML first. "
                    "Reject removes it from the test set.")  # fmt: skip
        idx = gr.Number(value=first_pending(), precision=0, label="Case index (0-based)")
        head = gr.Markdown()
        with gr.Row():
            prev_btn = gr.Button("◀ Previous")
            next_btn = gr.Button("Next ▶")
            pend_btn = gr.Button("Next pending")
        body = gr.Markdown()
        note = gr.Textbox(label="Note (why rejected / what you changed)")
        with gr.Row():
            ok = gr.Button("Approve", variant="primary")
            ed = gr.Button("Approve (I edited the YAML)")
            ch = gr.Button("Needs change (Claude to fix)")
            rj = gr.Button("Reject", variant="stop")
        counts = gr.Textbox(label="Status of this track", lines=6)
        idx.change(show, [idx], [head, body, counts])
        ui.load(show, [idx], [head, body, counts])
        prev_btn.click(lambda i: i - 1, [idx], [idx])
        next_btn.click(lambda i: i + 1, [idx], [idx])
        pend_btn.click(first_pending, None, [idx])
        for btn, verdict in ((ok, "approved"), (ed, "edited"), (ch, "needs_change"),
                             (rj, "rejected")):  # fmt: skip
            btn.click(lambda i, n, v=verdict: decide(i, v, n), [idx, note],
                      [idx, head, body, counts, note])  # fmt: skip
    return ui


PACKET = DRAFTS / "review_packet.md"


def write_packet(path: Path = PACKET) -> int:
    """Every draft rendered for a reviewer who can't run code (e.g. another agent)."""
    parts = [
        "# Planner-Bench review packet",
        "",
        "Generated by `python -m toolsmith.data.drafts packet` from `data/bench/drafts/*.yaml`. "
        "Do not edit; edit the YAML and regenerate. Brief: `docs/review_brief.md`.",
        "",
    ]
    n = 0
    for track in ("A", "B"):
        parts.append(f"# Track {track}\n")
        for raw, rec, problems in build_all(track):
            n += 1
            parts.append(f"<!-- draft_sha256: {draft_sha(raw)} -->")
            if problems or rec is None:
                parts.append(f"## {raw['id']}\n\n**BUILD PROBLEMS:** {problems}\n")
                continue
            parts.append(render(rec, raw) + "\n\n---\n")
    path.write_text("\n".join(parts), encoding="utf-8")
    return n


def record(reviewer: str, path: Path) -> str:
    """Import verdicts from a JSONL file of {"id", "verdict", "note"} lines (e.g. from a review
    agent). Each verdict is tied to the current draft's hash; `edited` is not accepted here."""
    drafts = {raw["id"]: raw for track in ("A", "B") for raw, _ in load_drafts(track)}
    now = datetime.now().astimezone().isoformat(timespec="seconds")
    n = 0
    REVIEW_FILE.parent.mkdir(parents=True, exist_ok=True)
    with REVIEW_FILE.open("a", encoding="utf-8", newline="\n") as out:
        for line in path.read_text(encoding="utf-8").splitlines():
            if not line.strip():
                continue
            item = json.loads(line)
            if item["id"] not in drafts:
                raise ValueError(f"unknown draft id {item['id']}")
            if item["verdict"] not in ("approved", "needs_change", "rejected"):
                raise ValueError(f"{item['id']}: verdict must be approved/needs_change/rejected")
            v = Verdict(
                id=item["id"],
                verdict=item["verdict"],
                note=item.get("note", ""),
                reviewer=reviewer,
                at=now,
                draft_sha256=draft_sha(drafts[item["id"]]),
            )
            out.write(v.model_dump_json() + "\n")
            n += 1
    return f"recorded {n} verdicts from {reviewer}"


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument(
        "command",
        choices=["check", "status", "review", "finalize", "packet", "record", "spotcheck"],
    )
    parser.add_argument("--reviewer", help="record: who produced the verdicts")
    parser.add_argument("--file", type=Path, help="record: JSONL of verdicts")
    parser.add_argument("--ids", type=Path, help="review: only the case IDs listed in this file")
    args = parser.parse_args()
    if args.command == "packet":
        print(f"{write_packet()} drafts -> {PACKET.relative_to(ROOT).as_posix()}")
        return
    if args.command == "record":
        if not (args.reviewer and args.file):
            sys.exit("record needs --reviewer and --file")
        print(record(args.reviewer, args.file))
        return
    if args.command == "check":
        n_bad = 0
        for track in ("A", "B"):
            built = build_all(track)
            for raw, _, problems in built:
                if problems:
                    n_bad += 1
                    print(f"{raw['id']}: " + " | ".join(problems))
            tags: dict[str, int] = {}
            for raw, _, _ in built:
                tags[raw["tags"][0]] = tags.get(raw["tags"][0], 0) + 1
            print(f"Track {track}: {len(built)} drafts; primary tags {dict(sorted(tags.items()))}")
        sys.exit(1 if n_bad else 0)
    elif args.command == "status":
        for track in ("A", "B"):
            print(f"Track {track}: {status(track)}")
    elif args.command == "review":
        only = read_ids(args.ids) if args.ids else None
        review_ui(only).launch(server_port=7862, inbrowser=True)
    elif args.command == "spotcheck":
        print(spotcheck())
    else:
        print(finalize())


if __name__ == "__main__":
    main()
