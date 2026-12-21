"""SFT rows and the xLAM conversion: pure-Python parts (no tokenizer, no network)."""

from __future__ import annotations

import json

import pytest

from toolsmith.data.xlam import UnsupportedTypeError, convert, parse_type, tool_schema
from toolsmith.train.rows import segments, template_messages
from toolsmith.train.sft import DataCfg, select_planner, select_xlam


def test_segments_end_at_the_last_trained_turn_before_each_user_message() -> None:
    roles = ["system", "user", "assistant", "tool", "assistant", "user", "assistant", "user"]
    msgs = [{"role": r} for r in roles]
    assert list(segments(msgs, [2, 4, 6])) == [(5, [2, 4]), (7, [6])]
    assert list(segments(msgs, [6])) == [(7, [6])]


def test_tool_call_arguments_become_objects_for_the_template() -> None:
    chat = [{"role": "assistant", "content": None, "tool_calls": [
        {"id": "c1", "type": "function", "function": {"name": "f", "arguments": '{"a": 1}'}}
    ]}]  # fmt: skip
    out = template_messages(chat)
    assert out[0]["tool_calls"][0]["function"]["arguments"] == {"a": 1}
    assert chat[0]["tool_calls"][0]["function"]["arguments"] == '{"a": 1}'  # input untouched


@pytest.mark.parametrize(
    ("raw", "schema", "optional"),
    [
        ("str", {"type": "string"}, False),
        ("int, optional", {"type": "integer"}, True),
        ("str, optional, default='en'", {"type": "string"}, True),
        ("List[int]", {"type": "array", "items": {"type": "integer"}}, False),
        ("List[Union[int, float]]", {"type": "array", "items": {"type": "number"}}, False),
        ("Tuple[float, float]", {"type": "array", "items": {"type": "number"}}, False),
        ("List[List[str]]", {"type": "array", "items": {"type": "array",
                                                        "items": {"type": "string"}}}, False),
        ("Dict", {"type": "object"}, False),
        ("set", {"type": "array"}, False),
    ],
)  # fmt: skip
def test_xlam_types_map_to_json_schema(raw: str, schema: dict[str, object], optional: bool) -> None:
    assert parse_type(raw) == (schema, optional)


def test_callable_types_are_rejected() -> None:
    with pytest.raises(UnsupportedTypeError):
        parse_type("Callable[[float], float]")


def test_a_record_becomes_a_user_query_and_one_assistant_message_with_its_calls() -> None:
    record = {
        "id": 7,
        "query": "Weather in Oslo and in Lima?",
        "tools": json.dumps([{"name": "weather", "description": "Current weather.",
                              "parameters": {"city": {"type": "str", "description": "City."},
                                             "units": {"type": "str, optional",
                                                       "description": "Units.", "default": ""}}}]),
        "answers": json.dumps([{"name": "weather", "arguments": {"city": "Oslo"}},
                               {"name": "weather", "arguments": {"city": "Lima"}}]),
    }  # fmt: skip
    out = convert(record)
    assert out["id"] == "xlam-7"
    user, assistant = out["messages"]
    assert user == {"role": "user", "content": "Weather in Oslo and in Lima?"}
    assert [json.loads(c["function"]["arguments"]) for c in assistant["tool_calls"]] == [
        {"city": "Oslo"},
        {"city": "Lima"},
    ]
    params = out["tools"][0]["function"]["parameters"]
    assert params["required"] == ["city"]


def test_a_parameter_with_a_default_is_not_required() -> None:
    tool = {"name": "t", "parameters": {"k": {"type": "str", "description": "", "default": "x"}}}
    assert tool_schema(tool)["function"]["parameters"]["required"] == []


def test_ablation_subsets_are_seeded_and_nested() -> None:
    from toolsmith.data.sft import SFTExample

    lines = (
        __import__("pathlib")
        .Path(__file__)
        .resolve()
        .parents[1]
        .joinpath("data/train/skeletons.jsonl")
        .read_text(encoding="utf-8")
        .splitlines()[:200]
    )
    exs = [SFTExample.model_validate_json(ln) for ln in lines]
    quarter = select_planner(exs, DataCfg(planner_fraction=0.25), 1)
    half = select_planner(exs, DataCfg(planner_fraction=0.5), 1)
    assert len(quarter) == 50 and len(half) == 100
    assert {e.id for e in quarter} <= {e.id for e in half}
    assert select_planner(exs, DataCfg(planner_fraction=0.5), 1) == half
    no_multi = select_planner(exs, DataCfg(multi_fraction=0.0), 1)
    assert all(e.kind == "single" for e in no_multi)
    assert len(select_xlam([{}] * 100, n_planner=80, share=0.2)) == 20
