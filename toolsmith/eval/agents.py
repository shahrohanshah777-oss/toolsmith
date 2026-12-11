"""Agents: anything that turns a conversation into the next assistant message.

`OpenAIAgent` talks to any OpenAI-compatible endpoint (vLLM, Groq, llama.cpp server). The server
parses tool calls with its own parser (e.g. vLLM `--tool-call-parser qwen3_coder`), so every model
is scored on the same OpenAI-format output. `ScriptedAgent` replays fixed turns for tests and smoke
runs.
"""

from __future__ import annotations

import json
import os
import time
from typing import Any, Protocol

from pydantic import BaseModel, Field

from toolsmith.eval.records import Message, ToolCall


class AgentTurn(BaseModel):
    message: Message
    latency_s: float = 0.0
    prompt_tokens: int | None = None
    completion_tokens: int | None = None
    error: str | None = None  # transport or server error; message is then empty
    # Set when the server refused the model's own tool call (see `rejected_call_message`). The
    # message then holds what the model generated, and it is scored like any other answer.
    server_rejection: str | None = None


def rejected_call_message(body: object) -> tuple[Message, str] | None:
    """The model's answer from a server's "invalid tool call" rejection, or None for other errors.

    Groq checks tool-call arguments against the schema and answers HTTP 400 with
    `code: "tool_use_failed"` instead of returning a malformed call. The body carries what the
    model generated in `failed_generation`, for example
    `{"name": "set_level", "arguments": {"level": "high"}}` (checked against Groq on 2026-12-11).
    That is a wrong answer, not a failed request: treating it as a request error would drop the
    case from the score (inflating accuracy) and retry it forever. vLLM returns such calls
    unchecked, so the self-hosted base model's bad calls are scored the same way.

    A generation that parses as one call or a list of calls becomes those tool calls; the
    simulator then marks them invalid. Text that does not parse becomes plain content, as vLLM
    returns output its tool parser cannot read.
    """
    if not isinstance(body, dict):
        return None
    err = body.get("error", body)
    if not isinstance(err, dict) or err.get("code") != "tool_use_failed":
        return None
    reason = str(err.get("message") or "tool_use_failed")
    raw = err.get("failed_generation")
    text = raw if isinstance(raw, str) else json.dumps(raw)
    try:
        parsed: Any = json.loads(text) if isinstance(raw, str) else raw
    except json.JSONDecodeError:
        parsed = None
    items = parsed if isinstance(parsed, list) else [parsed]
    calls: list[ToolCall] = []
    for item in items:
        if not (isinstance(item, dict) and isinstance(item.get("name"), str)):
            return Message(role="assistant", content=text), reason
        args = item.get("arguments", {})
        calls.append(
            ToolCall(
                id="",  # Groq gives none; the episode runner assigns one
                name=item["name"],
                arguments=args if isinstance(args, str) else json.dumps(args),
            )
        )
    return Message(role="assistant", content=None, tool_calls=calls), reason


class Agent(Protocol):
    def respond(self, messages: list[Message], tools: list[dict[str, Any]]) -> AgentTurn: ...


class DecodingConfig(BaseModel):
    """Identical for every model in a comparison (CLAUDE.md §4.5)."""

    temperature: float = 0.0
    top_p: float = 1.0
    max_tokens: int = 1024
    seed: int | None = 3407
    extra_body: dict[str, Any] = Field(default_factory=dict)


class OpenAIAgent:
    def __init__(
        self,
        base_url: str,
        model: str,
        api_key_env: str | None = None,
        decoding: DecodingConfig | None = None,
        timeout_s: float = 120.0,
    ) -> None:
        from openai import OpenAI  # light import, but kept lazy like the other clients

        key = os.environ.get(api_key_env, "") if api_key_env else ""
        self.client = OpenAI(base_url=base_url, api_key=key or "none", timeout=timeout_s)
        self.model = model
        self.decoding = decoding or DecodingConfig()

    def respond(self, messages: list[Message], tools: list[dict[str, Any]]) -> AgentTurn:
        d = self.decoding
        t0 = time.perf_counter()
        try:
            # The SDK's overloads type messages as TypedDicts; ours are plain dicts in that shape.
            create: Any = self.client.chat.completions.create
            resp = create(
                model=self.model,
                messages=[m.to_openai() for m in messages],
                tools=tools,
                tool_choice="auto",
                temperature=d.temperature,
                top_p=d.top_p,
                max_tokens=d.max_tokens,
                seed=d.seed,
                extra_body=d.extra_body or None,
            )
        except Exception as exc:  # network, rate limit, server error: recorded, not raised
            rejected = rejected_call_message(getattr(exc, "body", None))
            if rejected is not None:
                message, reason = rejected
                return AgentTurn(
                    message=message,
                    latency_s=time.perf_counter() - t0,
                    server_rejection=reason,
                )
            return AgentTurn(
                message=Message(role="assistant", content=None),
                latency_s=time.perf_counter() - t0,
                error=f"{type(exc).__name__}: {exc}",
            )
        latency = time.perf_counter() - t0
        msg = resp.choices[0].message
        calls = [
            ToolCall(id=c.id, name=c.function.name, arguments=c.function.arguments or "")
            for c in (msg.tool_calls or [])
            if c.type == "function"
        ]
        usage = resp.usage
        return AgentTurn(
            message=Message(role="assistant", content=msg.content, tool_calls=calls),
            latency_s=latency,
            prompt_tokens=usage.prompt_tokens if usage else None,
            completion_tokens=usage.completion_tokens if usage else None,
        )


class ScriptedAgent:
    """Replays a fixed list of assistant messages, one per call."""

    def __init__(self, turns: list[Message]) -> None:
        self._turns = list(turns)

    def respond(self, messages: list[Message], tools: list[dict[str, Any]]) -> AgentTurn:
        if not self._turns:
            return AgentTurn(message=Message(role="assistant", content="(script finished)"))
        return AgentTurn(message=self._turns.pop(0))
