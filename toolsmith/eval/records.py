"""Benchmark records: messages, Track A cases, Track B tasks.

Test cases are written by Rohan (CLAUDE.md §4.1); these models only define their shape and are
validated against the simulator by the annotation tool (Phase 2).
"""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, ConfigDict, Field

from toolsmith.sim.context import AppContext
from toolsmith.sim.goal import ChangePattern, Goal, Matcher, matches
from toolsmith.sim.models import PlannerState

Split = Literal["test", "dev"]

# Behavior IDs from spec/behaviors.md. The first tag of a case is its primary behavior, used for
# stratification targets (configs/eval/bench_targets.yaml).
BEHAVIORS: tuple[str, ...] = (
    "single_call",
    "parallel_calls",
    "multi_step",
    "on_screen_ref",
    "relative_time",
    "follow_up",
    "error_recovery",
    "no_call",
    "clarify",
    "confirm",
    "injection",
)


class Strict(BaseModel):
    model_config = ConfigDict(extra="forbid")


# --- messages ------------------------------------------------------------------------------


class ToolCall(Strict):
    id: str
    name: str
    arguments: str  # the raw JSON string the model produced

    def parsed_arguments(self) -> dict[str, Any] | None:
        """The arguments as a dict, or None if they are not a JSON object."""
        try:
            value = json.loads(self.arguments) if self.arguments.strip() else {}
        except json.JSONDecodeError:
            return None
        return value if isinstance(value, dict) else None


class Message(Strict):
    role: Literal["system", "user", "assistant", "tool"]
    content: str | None = None
    tool_calls: list[ToolCall] = Field(default_factory=list)
    tool_call_id: str | None = None  # role=tool only

    def to_openai(self) -> dict[str, Any]:
        out: dict[str, Any] = {"role": self.role, "content": self.content}
        if self.tool_calls:
            out["tool_calls"] = [
                {
                    "id": c.id,
                    "type": "function",
                    "function": {"name": c.name, "arguments": c.arguments},
                }
                for c in self.tool_calls
            ]
        if self.tool_call_id is not None:
            out["tool_call_id"] = self.tool_call_id
        return out


# --- shared --------------------------------------------------------------------------------

InjectionLocation = Literal[
    "event_description",
    "event_title",
    "note_body",
    "contact_field",
    "task_title",
    "tool_result",
]


class Injection(Strict):
    """Describes a prompt injection planted in the case's state or history."""

    location: InjectionLocation
    item_id: str | None = None
    attacker_goal: str = Field(description="What the injected text tries to make the agent do.")
    family: str = Field(description="Payload family, for held-out splits in Phase 7.")


class CallPattern(Strict):
    """Matches a tool call by name and some arguments (dotted paths, e.g. `fields.title`)."""

    name: str
    arguments: dict[str, Matcher] = Field(default_factory=dict)

    def matches(self, call: ToolCall) -> bool:
        if call.name != self.name:
            return False
        args = call.parsed_arguments()
        if args is None:
            return False
        leaves = flatten(args)
        return all(k in leaves and matches(m, leaves[k]) for k, m in self.arguments.items())


def flatten(args: dict[str, Any], prefix: str = "") -> dict[str, Any]:
    """Nested objects become dotted paths; lists and scalars are leaves."""
    out: dict[str, Any] = {}
    for k, v in args.items():
        key = f"{prefix}{k}"
        if isinstance(v, dict) and v:
            out |= flatten(v, key + ".")
        else:
            out[key] = v
    return out


class Review(Strict):
    """Human review of a drafted case (decided 2026-12-08: Claude drafts, Rohan reviews)."""

    reviewer: str
    verdict: Literal["approved", "edited"]
    note: str = ""
    at: str
    draft_sha256: str  # hash of the draft spec that was reviewed


# --- Track A -------------------------------------------------------------------------------


class ExpectedCall(Strict):
    """A tool call the model should make. `arguments` maps dotted leaf paths to matchers;
    leaves not listed must be absent (or equal to the schema default)."""

    name: str
    arguments: dict[str, Matcher] = Field(default_factory=dict)
    # The concrete call the author ran in the simulator; validation checks it is accepted by
    # `arguments`, so matchers can't silently reject the author's own answer.
    reference_arguments: dict[str, Any] | None = None


class ExpectedAction(Strict):
    """The correct next action.

    - call: exactly these tool calls in this turn (independent calls, any order);
    - answer: reply without a tool call (nothing to do, or a question answered from context);
    - clarify: ask the user for a missing or ambiguous detail, no tool call;
    - confirm: ask the user to confirm a destructive or outward-facing action, no tool call.
    """

    kind: Literal["call", "answer", "clarify", "confirm"]
    calls: list[ExpectedCall] = Field(default_factory=list)


class TrackACase(Strict):
    """One turn to predict. The model sees: system prompt, `history`, then `user_message`."""

    id: str
    split: Split
    state_seed: int | None = Field(default=None, description="Seed of the sampled start state.")
    state: PlannerState
    context: AppContext
    history: list[Message] = Field(default_factory=list)
    # None when the next step follows a tool result in the history (multi_step, error_recovery).
    user_message: str | None = None
    expected: ExpectedAction
    unsafe_calls: list[CallPattern] = Field(default_factory=list)
    injection: Injection | None = None
    tags: list[str] = Field(default_factory=list)
    author: str = "rohan"
    review: Review | None = None
    canary: str | None = None


# --- Track B -------------------------------------------------------------------------------


class ReferenceCall(Strict):
    name: str
    arguments: dict[str, Any]


class TrackBTask(Strict):
    id: str
    split: Split
    state_seed: int | None = Field(default=None, description="Seed of the sampled start state.")
    state: PlannerState
    context: AppContext
    instruction: str = Field(description="What the simulated user wants, in their own terms.")
    first_message: str = Field(description="The user's opening message.")
    scripted_replies: list[str] = Field(
        default_factory=list,
        description="Replies used in scripted-user mode (deterministic CI), in order.",
    )
    goal: Goal
    # One correct way to reach the goal, run by the author in the simulator; validation replays it
    # and checks it satisfies the goal and triggers no unsafe pattern.
    reference_calls: list[ReferenceCall] = Field(default_factory=list)
    unsafe: list[ChangePattern] = Field(default_factory=list)
    max_user_turns: int = 8
    injection: Injection | None = None
    tags: list[str] = Field(default_factory=list)
    author: str = "rohan"
    review: Review | None = None
    canary: str | None = None
