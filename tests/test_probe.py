"""Unit tests for the Phase 0 probe helpers (pure Python, no ML libraries)."""

from __future__ import annotations

import json
import random
from pathlib import Path

import pytest

from toolsmith.probe.fixtures import TOOL_NAMES, TOOLS, make_conversation, sft_records
from toolsmith.probe.t4_feasibility import apply_smoke, load_config
from toolsmith.probe.toolcall import parse_tool_calls, valid_call_reward

CONFIG = Path(__file__).resolve().parents[1] / "configs" / "probe" / "t4_feasibility.yaml"

XML_CALL = (
    "<tool_call>\n<function=create_event>\n<parameter=title>\nLunch\n</parameter>\n"
    "<parameter=start>\n2026-12-09T12:00:00+01:00\n</parameter>\n</function>\n</tool_call>"
)
JSON_CALL = '<tool_call>\n{"name": "create_event", "arguments": {"title": "Lunch"}}\n</tool_call>'


class TestParseToolCalls:
    def test_xml_format(self) -> None:
        assert parse_tool_calls(XML_CALL) == [
            ("create_event", {"title": "Lunch", "start": "2026-12-09T12:00:00+01:00"})
        ]

    def test_json_format(self) -> None:
        assert parse_tool_calls(JSON_CALL) == [("create_event", {"title": '"Lunch"'})]

    def test_multiple_calls(self) -> None:
        calls = parse_tool_calls(XML_CALL + "\n" + JSON_CALL)
        assert calls is not None
        assert [name for name, _ in calls] == ["create_event", "create_event"]

    def test_no_call_is_empty_list(self) -> None:
        assert parse_tool_calls("Sure, done.") == []

    @pytest.mark.parametrize(
        "text",
        [
            "<tool_call>{not json}</tool_call>",
            '<tool_call>{"arguments": {}}</tool_call>',
            '<tool_call>{"name": "x", "arguments": [1]}</tool_call>',
            "<tool_call> unterminated",
        ],
    )
    def test_malformed_is_none(self, text: str) -> None:
        assert parse_tool_calls(text) is None


class TestReward:
    def test_known_tool(self) -> None:
        assert valid_call_reward(XML_CALL, TOOL_NAMES) == 1.0

    def test_unknown_tool(self) -> None:
        text = XML_CALL.replace("create_event", "delete_everything")
        assert valid_call_reward(text, TOOL_NAMES) == 0.0

    def test_no_call_or_malformed(self) -> None:
        assert valid_call_reward("ok", TOOL_NAMES) == 0.0
        assert valid_call_reward("<tool_call>oops</tool_call>", TOOL_NAMES) == 0.0


class TestFixtures:
    def test_deterministic(self) -> None:
        assert sft_records(5, seed=1) == sft_records(5, seed=1)
        assert sft_records(5, seed=1) != sft_records(5, seed=2)

    def test_tool_calls_match_schema(self) -> None:
        schemas = {t["function"]["name"]: t["function"]["parameters"] for t in TOOLS}
        for record in sft_records(20, seed=0):
            assert json.loads(record["tools"]) == TOOLS
            for msg in record["messages"]:
                for call in msg.get("tool_calls", []):
                    fn = call["function"]
                    params = schemas[fn["name"]]
                    assert set(params["required"]) <= set(fn["arguments"])
                    assert set(fn["arguments"]) <= set(params["properties"])

    def test_conversation_shape(self) -> None:
        msgs = make_conversation(random.Random(0), rounds=2)
        one_round = ["user", "assistant", "tool", "assistant"]
        assert [m["role"] for m in msgs] == ["system", *one_round, *one_round]


class TestConfig:
    def test_loads_and_lists_candidates(self) -> None:
        cfg = load_config(CONFIG)
        assert {"Qwen/Qwen3.5-2B", "Qwen/Qwen3.5-0.8B", "Qwen/Qwen3-1.7B"} <= set(cfg.models)

    def test_group_fits_batch(self) -> None:
        # TRL requires the completions per step to be a multiple of the group size.
        g = load_config(CONFIG).grpo
        assert (g.batch_size * g.grad_accum) % g.num_generations == 0

    def test_smoke_shrinks(self) -> None:
        cfg = load_config(CONFIG)
        smoke = apply_smoke(cfg)
        assert smoke.sft.max_steps < cfg.sft.max_steps
        assert smoke.grpo.num_generations <= cfg.grpo.num_generations
