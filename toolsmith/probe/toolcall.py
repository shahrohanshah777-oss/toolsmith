"""Minimal tool-call detection for the probes' GRPO reward and serving check.

Handles the two native formats of the candidate models:

- Qwen3.5 (XML): ``<tool_call><function=NAME><parameter=ARG>v</parameter></function></tool_call>``
- Qwen3 (Hermes JSON): ``<tool_call>{"name": NAME, "arguments": {...}}</tool_call>``

This is deliberately small. The real parser and scorer are built and unit-tested in Phase 1.
"""

from __future__ import annotations

import json
import re

_BLOCK = re.compile(r"<tool_call>\s*(.*?)\s*</tool_call>", re.DOTALL)
_XML_FUNCTION = re.compile(r"^<function=([A-Za-z_][A-Za-z0-9_]*)>(.*)</function>$", re.DOTALL)
_XML_PARAM = re.compile(r"<parameter=([A-Za-z_][A-Za-z0-9_]*)>\n?(.*?)\n?</parameter>", re.DOTALL)


def parse_tool_calls(text: str) -> list[tuple[str, dict[str, str]]] | None:
    """Return the (name, raw arguments) of every tool call in `text`.

    Returns None if any `<tool_call>` block is malformed, and an empty list if there are none.
    Argument values are returned as raw strings for XML calls and JSON-encoded for Hermes calls.
    """
    calls: list[tuple[str, dict[str, str]]] = []
    for body in _BLOCK.findall(text):
        xml = _XML_FUNCTION.match(body)
        if xml:
            name, inner = xml.group(1), xml.group(2)
            calls.append((name, {k: v for k, v in _XML_PARAM.findall(inner)}))
            continue
        try:
            obj = json.loads(body)
        except json.JSONDecodeError:
            return None
        if not isinstance(obj, dict) or not isinstance(obj.get("name"), str):
            return None
        args = obj.get("arguments", {})
        if not isinstance(args, dict):
            return None
        calls.append((obj["name"], {k: json.dumps(v) for k, v in args.items()}))
    if "<tool_call>" in text and not calls:
        return None
    return calls


def valid_call_reward(text: str, known_tools: frozenset[str]) -> float:
    """1.0 if `text` holds at least one well-formed call and every call names a known tool."""
    calls = parse_tool_calls(text)
    if not calls:
        return 0.0
    return 1.0 if all(name in known_tools for name, _ in calls) else 0.0
