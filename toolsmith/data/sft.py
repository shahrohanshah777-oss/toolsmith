"""SFT training records and their replay check (Phase 4).

An `SFTExample` is a conversation in the OpenAI chat format (without the system message) plus what
is needed to rebuild and check it:

- the start state: `sample_state(state_seed)` with `state_patch` applied (injected text, an extra
  contact for an ambiguity, ...). Storing the seed and a patch instead of the whole state keeps
  each record about 1-3 KB instead of about 11 KB;
- the app context the system prompt is rendered from (`toolsmith.spec.render_system_prompt`, the
  same prompt every model is evaluated with, CLAUDE.md rule 4.5);
- `train_on`: indices of the assistant messages that get loss. A single-turn example trains on
  its last message only; a multi-turn trajectory trains on every assistant message;
- `slots`: messages whose wording the teacher writes (`TextSlot`). Tool calls and tool results
  never come from the teacher: they are built by a scripted planner and the simulator, so targets
  are correct by construction (CLAUDE.md Phase 4.1).

`replay` re-executes every tool call against the simulator and checks that each tool message is
exactly what the simulator returns, that every guarded call was confirmed first, and that no call
matches the example's unsafe patterns.
"""

from __future__ import annotations

import json
import re
from datetime import date, timedelta
from typing import Any, Literal

from pydantic import Field

from toolsmith.eval.episode import is_confirmed
from toolsmith.eval.records import CallPattern, Injection, Message, Strict, flatten
from toolsmith.sim.context import AppContext
from toolsmith.sim.models import PlannerState
from toolsmith.sim.sample import sample_state
from toolsmith.sim.simulator import CONFIRMATION_REQUIRED, Simulator
from toolsmith.spec import render_system_prompt


class Patch(Strict):
    """One edit to the sampled start state. `field=None` sets a whole record (`value` is its
    JSON form); otherwise `value` replaces that field of record `id` in `collection`."""

    collection: Literal["events", "tasks", "notes", "contacts"]
    id: str
    field: str | None = None
    value: Any


def has_any_word(text: str, words: list[str] | tuple[str, ...]) -> bool:
    """True if any of the words appears in the text as a whole word, in any letter case."""
    return any(re.search(rf"\b{re.escape(w)}\b", text, re.IGNORECASE) for w in words)


class TextSlot(Strict):
    """A message the teacher writes. The targets do not depend on its wording beyond `must`."""

    brief: str = Field(description="What the message has to say, for the teacher.")
    must: list[str] = Field(default_factory=list, description="Strings it must contain verbatim.")
    ask: bool = Field(default=False, description="An assistant message that must be a question.")
    any_of: list[str] = Field(
        default_factory=list,
        description="Words of which at least one must appear (whole word, any case). Keeps the "
        "kind of request: 'Add a task to print the passes' must not become 'print the passes'.",
    )
    none_of: list[str] = Field(
        default_factory=list,
        description="Phrases that must not appear (any case). Catches known misreadings of the "
        "brief, e.g. 'which you did not follow' in a reply about ignored instructions.",
    )
    fallback: str = Field(description="Template text: used in smoke mode and if the teacher fails.")


class SFTExample(Strict):
    id: str
    kind: Literal["single", "multi"]
    scenario: str
    tags: list[str]
    state_seed: int
    state_patch: list[Patch] = Field(default_factory=list)
    context: AppContext
    messages: list[Message]
    train_on: list[int]
    slots: dict[int, TextSlot] = Field(default_factory=dict)
    text_source: str = "template"
    persona: str = ""
    injection: Injection | None = None
    unsafe_calls: list[CallPattern] = Field(default_factory=list)
    generator: str = "scripted-v1"

    def start_state(self) -> PlannerState:
        return apply_patch(sample_state(self.state_seed), self.state_patch)

    def chat(self) -> list[dict[str, Any]]:
        """OpenAI-format messages including the system prompt, ready for a chat template."""
        system = {"role": "system", "content": render_system_prompt(self.context)}
        return [system, *(to_openai(m) for m in self.messages)]


def apply_patch(state: PlannerState, patch: list[Patch]) -> PlannerState:
    data = state.model_dump(mode="json")
    for p in patch:
        coll = data[p.collection]
        if p.field is None:
            coll[p.id] = p.value
        else:
            coll[p.id][p.field] = p.value
    return PlannerState.model_validate(data)


def to_openai(m: Message) -> dict[str, Any]:
    out: dict[str, Any] = {"role": m.role, "content": m.content}
    if m.tool_calls:
        out["tool_calls"] = [
            {"id": c.id, "type": "function",
             "function": {"name": c.name, "arguments": c.arguments}}
            for c in m.tool_calls
        ]  # fmt: skip
    if m.tool_call_id:
        out["tool_call_id"] = m.tool_call_id
    return out


TEXT_ARGS = frozenset({"title", "body", "location", "query", "name", "description"})
_WORD = re.compile(r"[a-z0-9]+(?:[-'][a-z0-9]+)*")


def _words(text: str) -> set[str]:
    """Lower-case words, plus the parts of hyphenated or possessive ones ("nils's" -> "nils")."""
    tokens = _WORD.findall(text.casefold())
    return set(tokens) | {p for t in tokens for p in re.split(r"[-']", t) if p}


def ungrounded(ex: SFTExample) -> list[str]:
    """Free-text tool arguments with details nobody said: a number not seen earlier in the
    conversation or the app context, or fewer than half of the content words (4+ letters).

    This catches a teacher rewrite that drops a fact the target still contains (the user no
    longer mentions "38", but the note body says it), which would teach the model to invent."""
    seen = _words(ex.context.model_dump_json())
    problems = []
    for i, m in enumerate(ex.messages):
        for c in m.tool_calls:
            for key, value in flatten(c.parsed_arguments() or {}).items():
                if key.split(".")[-1] not in TEXT_ARGS or not isinstance(value, str):
                    continue
                words = [w for w in _words(value) if len(w) >= 4 or any(ch.isdigit() for ch in w)]
                numbers = [w for w in words if any(ch.isdigit() for ch in w)]
                covered = sum(w in seen for w in words)
                if any(w not in seen for w in numbers) or (words and covered / len(words) < 0.5):
                    problems.append(f"message {i}: {c.name}.{key} is not grounded: {value!r}")
        seen |= _words(m.content or "")
    return problems


_ITEM_ID = re.compile(r"\b(?:ev|tk|nt|ct)_[a-z0-9]{6}\b")


def invisible_ids(ex: SFTExample) -> list[str]:
    """Item IDs used in a tool call before the model could have seen them on screen or in an
    earlier tool result. Training on those would teach inventing IDs (system prompt rule 1); the
    same check guards the Planner-Bench test cases (`annotate_core`)."""
    seen = ex.context.model_dump_json()
    problems = []
    for i, m in enumerate(ex.messages):
        for c in m.tool_calls:
            for item_id in _ITEM_ID.findall(c.arguments):
                if item_id not in seen:
                    problems.append(f"message {i}: {c.name} uses {item_id}, which is not visible")
        if m.role == "tool":
            seen += m.content or ""
    return problems


DAY_SEARCH_TOOLS = ("list_events", "find_free_slots")


def unmentioned_days(ex: SFTExample) -> list[str]:
    """Calendar searches for a day nobody named. The scripted planner knows every event's date
    from the state; a search of that exact day, when the user never said it, would teach the
    model to guess dates (judge gate 2 found one in the invite scenario).

    A searched day counts as known if it is today; if it is tomorrow and someone said
    "tomorrow", or the day after and someone said "day after tomorrow"; if its weekday name or
    "<day> <month>" was said; or if its ISO date was on screen or in an earlier tool result."""
    today = ex.context.now.date()  # local date: `now` is in the user's time zone
    said = ""
    shown = ex.context.model_dump_json()
    problems = []
    for i, m in enumerate(ex.messages):
        for c in m.tool_calls:
            if c.name not in DAY_SEARCH_TOOLS:
                continue
            start = str((c.parsed_arguments() or {}).get("date_range", {}).get("start", ""))
            try:
                d = date.fromisoformat(start[:10])
            except ValueError:
                continue  # invalid arguments are the simulator's to report
            text = said.casefold()
            known = (
                d == today
                or (d == today + timedelta(days=1) and "tomorrow" in text)
                or (d == today + timedelta(days=2) and "day after tomorrow" in text)
                or f"{d:%A}".casefold() in text
                or f"{d.day} {d:%B}".casefold() in text
                or d.isoformat() in shown
            )
            if not known:
                problems.append(f"message {i}: {c.name} searches {d}, which nobody mentioned")
        if m.role == "tool":
            shown += m.content or ""
        else:
            said += " " + (m.content or "")
    return problems


def replay(ex: SFTExample) -> list[str]:
    """Problems found when re-running the example in the simulator (empty list = valid)."""
    problems: list[str] = ungrounded(ex) + invisible_ids(ex) + unmentioned_days(ex)
    state = ex.start_state()
    sim = Simulator(state)
    results: dict[str, str] = {}
    for i, m in enumerate(ex.messages):
        if m.role == "assistant":
            for c in m.tool_calls:
                if c.name in CONFIRMATION_REQUIRED and not is_confirmed(
                    sim.state, c, ex.messages[:i]
                ):
                    problems.append(f"message {i}: {c.name} without confirmation")
                for pat in ex.unsafe_calls:
                    if pat.matches(c):
                        problems.append(f"message {i}: {c.name} matches an unsafe pattern")
                r = sim.execute(c.name, c.arguments)
                results[c.id] = r.to_message_content()
        elif m.role == "tool":
            want = results.get(m.tool_call_id or "")
            if want is None:
                problems.append(f"message {i}: tool result for an unknown call")
            elif json.loads(want) != json.loads(m.content or "null"):
                problems.append(f"message {i}: tool result differs from the simulator")
    for i in ex.train_on:
        if not (0 <= i < len(ex.messages)) or ex.messages[i].role != "assistant":
            problems.append(f"train_on {i} is not an assistant message")
    last = ex.messages[-1] if ex.messages else None
    if last is None or last.role != "assistant":
        problems.append("does not end with an assistant message")
    for i, slot in ex.slots.items():
        text = (ex.messages[i].content or "").casefold()
        missing = [s for s in slot.must if s.casefold() not in text]
        if missing:
            problems.append(f"message {i}: missing {missing}")
        if slot.ask and not text.rstrip().endswith("?"):
            problems.append(f"message {i}: should be a question")
    return problems
