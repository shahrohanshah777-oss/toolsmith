"""Demo session logic, separate from the Gradio UI (`app/planner_app.py`) so it can be tested.

A session holds the simulator, the conversation and a trace of every tool call and result. Unlike
benchmark runs, the demo also guards destructive and outward-facing tools at the app level: when
the agent calls `cancel_event`, `delete_task` or `send_invite`, the session pauses and the UI shows
Confirm / Reject buttons. A rejection goes back to the agent as a tool error. This product
safeguard sits on top of the model's own duty to ask first (spec/behaviors.md).
"""

from __future__ import annotations

import json
from typing import Any, Literal

from pydantic import BaseModel, Field

from toolsmith.eval.agents import Agent
from toolsmith.eval.records import Message, ToolCall
from toolsmith.sim.context import build_context
from toolsmith.sim.models import PlannerState
from toolsmith.sim.simulator import CONFIRMATION_REQUIRED, Simulator
from toolsmith.spec import load_tools, render_system_prompt


class TraceStep(BaseModel):
    kind: Literal["user", "assistant", "tool_call", "tool_result", "confirmation", "error"]
    data: dict[str, Any]


class Session:
    def __init__(self, state: PlannerState, agent: Agent, max_agent_steps: int = 8) -> None:
        self.sim = Simulator(state)
        self.agent = agent
        self.max_agent_steps = max_agent_steps
        self.transcript: list[Message] = []
        self.trace: list[TraceStep] = []
        self.pending: list[ToolCall] = []  # guarded calls waiting for the user's decision
        self._queue: list[ToolCall] = []  # calls after the guarded one in the same turn
        self._call_seq = 0

    @property
    def awaiting_confirmation(self) -> bool:
        return bool(self.pending)

    def _system(self) -> Message:
        # The demo screen changes as the user works, so the context is rebuilt every request.
        return Message(role="system", content=render_system_prompt(build_context(self.sim.state)))

    def send(self, text: str) -> None:
        if self.pending:
            raise RuntimeError("Confirm or reject the pending action first.")
        self.transcript.append(Message(role="user", content=text))
        self.trace.append(TraceStep(kind="user", data={"text": text}))
        self._run()

    def decide(self, approve: bool) -> None:
        """Resolve the pending guarded call, then let the agent continue."""
        call = self.pending.pop(0)
        self.trace.append(
            TraceStep(kind="confirmation", data={"tool": call.name, "approved": approve})
        )
        if approve:
            self._execute(call)
        else:
            self._tool_message(
                call,
                {"error": {"code": "user_rejected", "message": "The user rejected this action."}},
            )
        if self._drain_queue():
            self._run()

    def _tool_message(self, call: ToolCall, content: dict[str, Any]) -> None:
        self.transcript.append(
            Message(role="tool", tool_call_id=call.id, content=json.dumps(content))
        )
        self.trace.append(TraceStep(kind="tool_result", data={"tool": call.name, **content}))

    def _execute(self, call: ToolCall) -> None:
        result = self.sim.execute(call.name, call.arguments)
        self._tool_message(call, result.content)

    def _drain_queue(self) -> bool:
        """Run queued calls until the next guarded one. True when the agent may continue."""
        while self._queue:
            call = self._queue.pop(0)
            self.trace.append(
                TraceStep(kind="tool_call", data={"tool": call.name, "arguments": call.arguments})
            )
            if call.name in CONFIRMATION_REQUIRED:
                self.pending.append(call)
                return False
            self._execute(call)
        return True

    def _run(self) -> None:
        for _ in range(self.max_agent_steps):
            turn = self.agent.respond([self._system(), *self.transcript], load_tools())
            if turn.error:
                self.trace.append(TraceStep(kind="error", data={"error": turn.error}))
                self.transcript.append(
                    Message(role="assistant", content=f"(model error: {turn.error})")
                )
                return
            calls = []
            for c in turn.message.tool_calls:
                self._call_seq += 1
                calls.append(c.model_copy(update={"id": c.id or f"call_{self._call_seq}"}))
            msg = turn.message.model_copy(update={"tool_calls": calls})
            self.transcript.append(msg)
            if msg.content:
                self.trace.append(TraceStep(kind="assistant", data={"text": msg.content}))
            if not calls:
                return
            self._queue = calls
            if not self._drain_queue():
                return  # paused for confirmation
        self.trace.append(TraceStep(kind="error", data={"error": "agent step limit reached"}))

    def chat_history(self) -> list[dict[str, str]]:
        """User and assistant text for the chat panel."""
        return [
            {"role": m.role, "content": m.content}
            for m in self.transcript
            if m.role in ("user", "assistant") and m.content
        ]

    def pending_description(self) -> str:
        if not self.pending:
            return ""
        c = self.pending[0]
        return f"The assistant wants to run **{c.name}** with `{c.arguments}`."


class Backend(BaseModel):
    """Model backend for the demo: any OpenAI-compatible endpoint."""

    base_url: str
    model: str
    api_key_env: str | None = None
    extra_body: dict[str, Any] = Field(default_factory=dict)
