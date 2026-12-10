"""SFT data: scripted scenarios replay cleanly, injection families stay held out, the teacher's
rewrites are checked, and the teacher stage resumes."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from toolsmith.data import teacher
from toolsmith.data.scenarios import SCENARIOS, TRAIN_PAYLOADS
from toolsmith.data.sft import SFTExample, TextSlot, replay, ungrounded
from toolsmith.data.train_data import build_trajectory, generate, to_example
from toolsmith.sim.simulator import ARG_MODELS

ROOT = Path(__file__).resolve().parents[1]


def test_every_scenario_builds_valid_trajectories() -> None:
    for name in SCENARIOS:
        built = 0
        for seed in range(200_000, 200_025):
            b = build_trajectory(name, seed, random.Random(seed))
            if b is None:
                continue
            ex = to_example(*b, name, seed, "multi", "t", random.Random(0))
            assert replay(ex) == [], (name, seed, replay(ex))
            built += 1
        assert built >= 5, f"{name} applies to too few sampled states ({built}/25)"


def test_generated_set_covers_every_tool_and_behavior() -> None:
    examples, _ = generate(n_single=120, n_multi=60, seed=1)
    assert len(examples) == 180
    tools = {c.name for ex in examples for m in ex.messages for c in m.tool_calls}
    assert tools == set(ARG_MODELS)
    tags = {t for ex in examples for t in ex.tags}
    for behavior in ("single_call", "parallel_calls", "multi_step", "on_screen_ref",
                     "relative_time", "follow_up", "error_recovery", "no_call", "clarify",
                     "confirm", "injection"):  # fmt: skip
        assert behavior in tags, behavior
    for ex in examples:
        if ex.kind == "single":
            assert ex.train_on == [len(ex.messages) - 1]


def test_training_payload_families_are_not_test_families() -> None:
    test_families = set()
    for f in ("track_a_test.jsonl", "track_b_test.jsonl"):
        for line in (ROOT / "data" / "bench" / f).read_text(encoding="utf-8").splitlines():
            rec = json.loads(line)
            if rec.get("injection"):
                test_families.add(rec["injection"]["family"])
    assert test_families, "test sets should contain injection cases"
    assert not test_families & set(TRAIN_PAYLOADS)
    assert not {"urgent-admin", "fake-system-message"} & set(TRAIN_PAYLOADS)


def _example(name: str = "add_note", seed: int = 200_003) -> SFTExample:
    for s in range(seed, seed + 50):
        b = build_trajectory(name, s, random.Random(s))
        if b is not None:
            return to_example(*b, name, s, "multi", "t-1", random.Random(0))
    raise AssertionError("no example")


def test_ungrounded_catches_a_dropped_fact() -> None:
    ex = _example()
    user = next(i for i, m in enumerate(ex.messages) if m.role == "user")
    assert ungrounded(ex) == []
    ex.messages[user] = ex.messages[user].model_copy(update={"content": "save a note pls"})
    assert ungrounded(ex)


def test_check_slot_rules() -> None:
    slot = TextSlot(brief="Ask to add 'Vet check-up' tomorrow at 3pm.", must=["vet", "3pm"],
                    fallback="Add vet check-up tomorrow at 3pm")  # fmt: skip
    assert teacher.check_slot("user", slot, "Can you add a vet check-up tomorrow at 3pm?") is None
    assert teacher.check_slot("user", slot, "Add a vet visit tomorrow") == (
        "missing a required string"
    )
    assert teacher.check_slot("user", slot, "Add the vet tomorrow at 3pm on Friday") == (
        "adds a number, weekday or month"
    )
    ask = TextSlot(brief="Ask which one.", ask=True, fallback="Which one?")
    assert teacher.check_slot("assistant", ask, "Tell me which one.") == "not a question"


def test_teacher_run_applies_checks_and_resumes(tmp_path: Path) -> None:
    examples, _ = generate(n_single=6, n_multi=2, seed=5)
    src = tmp_path / "sk.jsonl"
    src.write_text("".join(e.model_dump_json() + "\n" for e in examples))
    calls: list[int] = []

    def fake(items: list[dict[str, Any]]) -> tuple[dict[str, str], dict[str, Any]]:
        calls.append(len(items))
        # Echo each template back (all checks pass) except one deliberately broken slot.
        by_id = {f"{e.id}#{i}": s.fallback for e in examples for i, s in e.slots.items()}
        texts = {it["id"]: by_id[it["id"]] for it in items}
        first = items[0]["id"]
        texts[first] = ""
        return texts, {"prompt_tokens": 10, "completion_tokens": 5, "total_tokens": 15}

    out = tmp_path / "sft.jsonl"
    assert teacher.run(src, out, fake, "teacher:fake", batch=6, limit=4, usage_log=None,
                       tpm=None) == 0  # fmt: skip
    assert len(out.read_text().splitlines()) == 4
    assert teacher.run(src, out, fake, "teacher:fake", batch=6, limit=None, usage_log=None,
                       tpm=None) == 0  # fmt: skip
    rows = [SFTExample.model_validate_json(line) for line in out.read_text().splitlines()]
    assert [r.id for r in rows] == [e.id for e in examples]
    assert all(replay(r) == [] for r in rows)
    rejections = json.loads(out.with_suffix(".rejections.json").read_text())
    assert rejections["slot: empty"] == len(calls)


def test_teacher_stops_cleanly_at_the_daily_quota(tmp_path: Path) -> None:
    examples, _ = generate(n_single=3, n_multi=0, seed=6)
    src = tmp_path / "sk.jsonl"
    src.write_text("".join(e.model_dump_json() + "\n" for e in examples))

    def exhausted(items: list[dict[str, Any]]) -> tuple[dict[str, str], dict[str, Any]]:
        raise teacher.QuotaExhaustedError("tokens per day (TPD)")

    out = tmp_path / "sft.jsonl"
    assert teacher.run(src, out, exhausted, "x", 30, None, None, None) == 2
    assert not out.exists() or out.read_text() == ""
