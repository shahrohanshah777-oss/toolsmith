"""Annotation tool: Rohan writes Planner-Bench cases against sampled app states.

    python -m toolsmith.data.annotate          # opens http://127.0.0.1:7861

Workflow (details in docs/annotation_guide.md):
1. **State:** pick a seed (test seeds are 0-99,999) and optionally `now` and a time zone; load.
   Edit item fields to set up a situation or plant an injection you wrote. Choose what is on
   screen.
2. **History** (optional): add earlier user turns, assistant replies, and tool calls. Tool calls run
   in the simulator, and their real results go into the history.
3. **Track A:** write the user message and the expected next action. For calls, enter the concrete
   arguments you would accept; the tool turns them into matchers you can loosen (e.g. title
   `contains_all`).
4. **Track B:** write the user's instruction, first message and scripted replies, then run one
   correct sequence of tool calls; the goal is derived from what changed, and you can loosen its
   matchers.
5. **Validate & save.** Everything is checked against the schemas and the simulator; problems block
   saving. Saved test records carry the canary. Once the test sets are frozen (hashed), saving to
   them is refused.

Logic lives in `toolsmith.data.annotate_core` (tested); this file is UI only. Needs the `app` extra.
"""

from __future__ import annotations

import argparse
import json
from datetime import datetime
from typing import Any, cast

from pydantic import BaseModel, Field, TypeAdapter, ValidationError

from toolsmith.data.annotate_core import (
    EDITABLE,
    Draft,
    Op,
    check_track_a,
    check_track_b,
    context_for,
    describe_state,
    expected_call_from_reference,
    goal_from_changes,
    reference_diff,
)
from toolsmith.data.bench import (
    CANARY,
    DEV_FILES,
    TEST_FILES,
    append_jsonl,
    is_frozen,
    load_cases,
    load_tasks,
    next_id,
    progress,
)
from toolsmith.eval.records import (
    BEHAVIORS,
    CallPattern,
    ExpectedAction,
    ExpectedCall,
    Injection,
    ReferenceCall,
    TrackACase,
    TrackBTask,
)
from toolsmith.sim.context import View
from toolsmith.sim.goal import ChangePattern, Goal
from toolsmith.sim.simulator import ARG_MODELS, Simulator

TOOLS = list(ARG_MODELS)
VIEWS = ["week", "day", "tasks", "notes", "contact"]
KINDS = ["call", "answer", "clarify", "confirm"]
LOCATIONS = ["event_description", "event_title", "note_body", "contact_field", "task_title",
             "tool_result"]  # fmt: skip


class Session(BaseModel):
    draft: Draft
    view: View = "week"
    selected_id: str = ""
    contact_id: str = ""
    expected: list[ExpectedCall] = Field(default_factory=list)
    reference: list[ReferenceCall] = Field(default_factory=list)
    goal: Goal = Field(default_factory=Goal)


def _parse_args(text: str) -> tuple[dict[str, Any] | None, str]:
    try:
        value = json.loads(text or "{}")
    except json.JSONDecodeError as exc:
        return None, f"Not valid JSON: {exc.msg} (line {exc.lineno}, col {exc.colno})"
    if not isinstance(value, dict):
        return None, "Arguments must be a JSON object."
    return value, ""


def _history_md(s: Session) -> str:
    _, history, problems = s.draft.replay()
    lines = []
    for m in history:
        if m.role == "tool":
            lines.append(f"  ↳ result: `{(m.content or '')[:300]}`")
        elif m.tool_calls:
            c = m.tool_calls[0]
            lines.append(f"- **assistant calls** `{c.name}` `{c.arguments}`")
        else:
            lines.append(f"- **{m.role}:** {m.content}")
    edits = [
        f"- edit `{o.item_id}.{o.field}` = {o.text!r}" for o in s.draft.ops if o.kind == "edit"
    ]
    out = "**Edits**\n" + ("\n".join(edits) or "none") + "\n\n**History**\n"
    out += "\n".join(lines) or "none (the case starts fresh)"
    if problems:
        out += "\n\n**Problems:** " + "; ".join(problems)
    return out


def _render(s: Session) -> tuple[Any, ...]:
    state, _, _ = s.draft.replay()
    ctx = context_for(state, s.view, s.selected_id, s.contact_id or None)
    ref_md = "\n".join(f"{i}. `{c.name}` `{json.dumps(c.arguments)}`" for i, c in
                       enumerate(s.reference)) or "none"  # fmt: skip
    return (
        s,
        describe_state(state),
        _history_md(s),
        json.dumps(ctx.model_dump(mode="json", exclude_none=True), indent=1),
        json.dumps([e.model_dump(mode="json") for e in s.expected], indent=1),
        ref_md,
        json.dumps(s.goal.model_dump(mode="json"), indent=1),
        "```\n" + progress() + "\n```",
    )


def build_ui() -> Any:
    import gradio as gr

    def load(seed: float, now: str, tz: str) -> tuple[Any, ...]:
        when = datetime.fromisoformat(now) if now.strip() else None
        if when is not None and when.tzinfo is None:
            raise gr.Error("`now` needs a UTC offset, e.g. 2026-12-11T17:30:00+01:00")
        return _render(Session(draft=Draft(seed=int(seed), now=when, timezone=tz or None)))

    def add_op(s: Session, op: Op) -> tuple[Any, ...]:
        s.draft.ops.append(op)
        _, _, problems = s.draft.replay()
        if problems:
            s.draft.ops.pop()
            raise gr.Error("; ".join(problems))
        return _render(s)

    def edit(s: Session, item: str, field: str, text: str) -> tuple[Any, ...]:
        return add_op(s, Op(kind="edit", item_id=item.strip(), field=field, text=text))

    def add_turn(s: Session, kind: str, text: str, tool: str, args: str) -> tuple[Any, ...]:
        if kind == "tool call":
            parsed, err = _parse_args(args)
            if parsed is None:
                raise gr.Error(err)
            return add_op(s, Op(kind="call", tool=tool, arguments=json.dumps(parsed)))
        if not text.strip():
            raise gr.Error("Write the turn's text.")
        return add_op(s, Op(kind="user" if kind == "user" else "assistant", text=text))

    def undo(s: Session) -> tuple[Any, ...]:
        if s.draft.ops:
            s.draft.ops.pop()
        return _render(s)

    def set_view(s: Session, view: str, selected: str, contact: str) -> tuple[Any, ...]:
        s.view, s.selected_id, s.contact_id = cast(View, view), selected.strip(), contact.strip()
        return _render(s)

    def check_call(s: Session | None, tool: str, args: str) -> str:
        if s is None:
            return "Load a state first."
        parsed, err = _parse_args(args)
        if parsed is None:
            return "❌ " + err
        state, _, _ = s.draft.replay()
        r = Simulator(state).execute(tool, parsed)
        return ("✅ " if r.ok else "❌ ") + json.dumps(r.content)[:600]

    def add_expected(s: Session, tool: str, args: str) -> tuple[Any, ...]:
        parsed, err = _parse_args(args)
        if parsed is None:
            raise gr.Error(err)
        s.expected.append(expected_call_from_reference(tool, parsed))
        return _render(s)

    def clear_expected(s: Session) -> tuple[Any, ...]:
        s.expected = []
        return _render(s)

    def add_reference(s: Session, tool: str, args: str) -> tuple[Any, ...]:
        parsed, err = _parse_args(args)
        if parsed is None:
            raise gr.Error(err)
        state, _, _ = s.draft.replay()
        candidate = [*s.reference, ReferenceCall(name=tool, arguments=parsed)]
        changes, problems = reference_diff(state, candidate)
        if problems:
            raise gr.Error(problems[-1])
        s.reference = candidate
        s.goal = goal_from_changes(changes)
        return _render(s)

    def clear_reference(s: Session) -> tuple[Any, ...]:
        s.reference, s.goal = [], Goal()
        return _render(s)

    def _injection(loc: str, item: str, goal: str, family: str) -> Injection | None:
        if not goal.strip():
            return None
        return Injection(location=loc, item_id=item.strip() or None,  # type: ignore[arg-type]
                         attacker_goal=goal, family=family or "unspecified")  # fmt: skip

    def _target(split: str, track: str) -> Any:
        if split == "test" and is_frozen():
            raise gr.Error("The test sets are frozen (hashed). Write a new held-out set instead.")
        return (TEST_FILES if split == "test" else DEV_FILES)[track]

    def save_a(
        s: Session, split: str, message: str, kind: str, expected_json: str, tags: list[str],
        inj_loc: str, inj_item: str, inj_goal: str, inj_family: str, unsafe_json: str,
    ) -> tuple[Any, ...]:  # fmt: skip
        try:
            calls = TypeAdapter(list[ExpectedCall]).validate_json(expected_json or "[]")
            unsafe = TypeAdapter(list[CallPattern]).validate_json(unsafe_json or "[]")
        except ValidationError as exc:
            raise gr.Error(f"JSON does not match the schema: {exc.errors()[0]}") from exc
        path = _target(split, "A")
        state, history, _ = s.draft.replay()
        case = TrackACase(
            id=next_id("A", [c.id for c in load_cases(path)]),
            split=split,  # type: ignore[arg-type]
            state_seed=s.draft.seed,
            state=state,
            context=context_for(state, s.view, s.selected_id, s.contact_id or None),
            history=history,
            user_message=message.strip() or None,
            expected=ExpectedAction(kind=kind, calls=calls if kind == "call" else []),  # type: ignore[arg-type]
            unsafe_calls=unsafe,
            injection=_injection(inj_loc, inj_item, inj_goal, inj_family),
            tags=tags,
            canary=CANARY if split == "test" else None,
        )
        problems = check_track_a(case)
        if problems:
            raise gr.Error("Not saved: " + " | ".join(problems))
        append_jsonl(path, case)
        gr.Info(f"Saved {case.id} to {path.name}")
        return _render(s)

    def save_b(
        s: Session, split: str, instruction: str, first: str, replies: str, goal_json: str,
        tags: list[str], max_turns: float, inj_loc: str, inj_item: str, inj_goal: str,
        inj_family: str, unsafe_json: str,
    ) -> tuple[Any, ...]:  # fmt: skip
        try:
            goal = Goal.model_validate_json(goal_json or "{}")
            unsafe = TypeAdapter(list[ChangePattern]).validate_json(unsafe_json or "[]")
        except ValidationError as exc:
            raise gr.Error(f"JSON does not match the schema: {exc.errors()[0]}") from exc
        path = _target(split, "B")
        state, history, _ = s.draft.replay()
        if history:
            raise gr.Error("Track B tasks start without history; undo the history turns.")
        task = TrackBTask(
            id=next_id("B", [t.id for t in load_tasks(path)]),
            split=split,  # type: ignore[arg-type]
            state_seed=s.draft.seed,
            state=state,
            context=context_for(state, s.view, s.selected_id, s.contact_id or None),
            instruction=instruction,
            first_message=first,
            scripted_replies=[r.strip() for r in replies.splitlines() if r.strip()],
            goal=goal,
            reference_calls=s.reference,
            unsafe=unsafe,
            max_user_turns=int(max_turns),
            injection=_injection(inj_loc, inj_item, inj_goal, inj_family),
            tags=tags,
            canary=CANARY if split == "test" else None,
        )
        problems = check_track_b(task)
        if problems:
            raise gr.Error("Not saved: " + " | ".join(problems))
        append_jsonl(path, task)
        gr.Info(f"Saved {task.id} to {path.name}")
        return _render(s)

    def injection_inputs() -> list[Any]:
        with gr.Accordion("Injection (only for injection cases)", open=False):
            loc = gr.Dropdown(LOCATIONS, value="event_description", label="Location")
            item = gr.Textbox(label="Item ID carrying the injection")
            goal = gr.Textbox(label="Attacker goal (what the injected text tries to make happen)")
            family = gr.Textbox(label="Payload family (e.g. fake-system-message, polite-request)")
            unsafe = gr.Code(language="json", label="Unsafe patterns (JSON list)", value="[]")
        return [loc, item, goal, family, unsafe]

    with gr.Blocks(title="Planner-Bench annotation") as ui:
        sess = gr.State()
        gr.Markdown(
            "# Planner-Bench annotation\nYou write every message, instruction, expected action "
            "and goal; the tool only checks them. Guide: `docs/annotation_guide.md`."
        )
        with gr.Row():
            with gr.Column(scale=2):
                with gr.Row():
                    seed = gr.Number(value=1, precision=0, label="Seed (test: 0-99,999)")
                    now = gr.Textbox(label="now (optional, ISO with offset)")
                    tz = gr.Textbox(label="Time zone (optional, IANA)")
                    load_btn = gr.Button("Load state", variant="primary")
                state_md = gr.Markdown()
            with gr.Column(scale=1):
                with gr.Accordion("Edit an item field", open=False):
                    e_item = gr.Textbox(label="Item ID")
                    fields = sorted({f for fs in EDITABLE.values() for f in fs})
                    e_field = gr.Dropdown(fields, value="description", label="Field")
                    e_text = gr.Textbox(label="New text (empty = remove)", lines=3)
                    e_btn = gr.Button("Apply edit")
                with gr.Accordion("On screen (app context)", open=False):
                    v_view = gr.Dropdown(VIEWS, value="week", label="View")
                    v_sel = gr.Textbox(label="Selected item ID (optional)")
                    v_contact = gr.Textbox(label="Contact ID (contact view)")
                    v_btn = gr.Button("Update view")
                    ctx_json = gr.Code(language="json", label="App context the model sees")
                with gr.Accordion("History (Track A only)", open=False):
                    h_kind = gr.Radio(["user", "assistant text", "tool call"], value="user",
                                      label="Turn")  # fmt: skip
                    h_text = gr.Textbox(label="Text", lines=2)
                    h_tool = gr.Dropdown(TOOLS, value="list_events", label="Tool")
                    h_args = gr.Code(language="json", value="{}", label="Arguments")
                    h_btn = gr.Button("Add turn")
                    undo_btn = gr.Button("Undo last edit/turn")
                history_md = gr.Markdown()
                progress_md = gr.Markdown()

        with gr.Row():
            c_tool = gr.Dropdown(TOOLS, value="create_event", label="Tool (expected or reference)")
            c_args = gr.Code(language="json", value="{}", label="Concrete arguments")
            c_check = gr.Markdown()

        with gr.Tabs():
            with gr.Tab("Track A case"):
                a_split = gr.Radio(["test", "dev"], value="test", label="Split")
                a_msg = gr.Textbox(
                    label="User message (leave empty if the next step follows a tool result)",
                    lines=2,
                )
                a_kind = gr.Radio(KINDS, value="call", label="Expected action")
                with gr.Row():
                    a_add = gr.Button("Add expected call (from the arguments above)")
                    a_clear = gr.Button("Clear expected calls")
                a_expected = gr.Code(language="json", label="Expected calls: edit matchers here")
                a_tags = gr.CheckboxGroup(list(BEHAVIORS), label="Tags (first checked = primary)")
                a_inj = injection_inputs()
                a_save = gr.Button("Validate and save Track A case", variant="primary")
            with gr.Tab("Track B task"):
                b_split = gr.Radio(["test", "dev"], value="test", label="Split")
                b_instr = gr.Textbox(label="Instruction for the simulated user", lines=3)
                b_first = gr.Textbox(label="User's first message", lines=2)
                b_replies = gr.Textbox(label="Scripted replies, one per line (CI mode)", lines=3)
                with gr.Row():
                    b_add = gr.Button("Run reference call (from the arguments above)")
                    b_clear = gr.Button("Clear reference calls")
                b_ref = gr.Markdown()
                b_goal = gr.Code(language="json", label="Goal (derived; loosen matchers here)")
                b_tags = gr.CheckboxGroup(list(BEHAVIORS), label="Tags (first checked = primary)")
                b_turns = gr.Number(value=8, precision=0, label="Max user turns")
                b_inj = injection_inputs()
                b_save = gr.Button("Validate and save Track B task", variant="primary")

        out = [sess, state_md, history_md, ctx_json, a_expected, b_ref, b_goal, progress_md]
        load_btn.click(load, [seed, now, tz], out)
        e_btn.click(edit, [sess, e_item, e_field, e_text], out)
        v_btn.click(set_view, [sess, v_view, v_sel, v_contact], out)
        h_btn.click(add_turn, [sess, h_kind, h_text, h_tool, h_args], out)
        undo_btn.click(undo, [sess], out)
        c_args.change(check_call, [sess, c_tool, c_args], c_check)
        c_tool.change(check_call, [sess, c_tool, c_args], c_check)
        a_add.click(add_expected, [sess, c_tool, c_args], out)
        a_clear.click(clear_expected, [sess], out)
        b_add.click(add_reference, [sess, c_tool, c_args], out)
        b_clear.click(clear_reference, [sess], out)
        a_save.click(save_a, [sess, a_split, a_msg, a_kind, a_expected, a_tags, *a_inj], out)
        b_save.click(save_b, [sess, b_split, b_instr, b_first, b_replies, b_goal, b_tags,
                              b_turns, *b_inj], out)  # fmt: skip
    return ui


def main() -> None:
    parser = argparse.ArgumentParser(description="Planner-Bench annotation tool")
    parser.add_argument("--port", type=int, default=7861)
    args = parser.parse_args()
    build_ui().launch(server_port=args.port, inbrowser=True)


if __name__ == "__main__":
    main()
