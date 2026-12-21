"""SFT data: scripted scenarios replay cleanly, injection families stay held out, the teacher's
rewrites are checked, and the teacher stage resumes."""

from __future__ import annotations

import json
import random
from pathlib import Path
from typing import Any

from toolsmith.data import judge, pools, teacher
from toolsmith.data.scenarios import (
    EVENT_IDEAS,
    NOTE_IDEAS,
    NOTE_REQUESTS,
    SCENARIOS,
    TASK_IDEAS,
    TRAIN_PAYLOADS,
)
from toolsmith.data.sft import (
    SFTExample,
    TextSlot,
    invisible_ids,
    replay,
    ungrounded,
    unmentioned_days,
)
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


def test_content_pools_do_not_occur_in_test_cases() -> None:
    tests = pools.test_texts()
    assert len(tests) > 1000
    found = [p for p, _, _ in TASK_IDEAS if pools.in_tests("tasks", {"phrase": p, "title": p},
                                                             tests)]  # fmt: skip
    found += [t for t, _ in EVENT_IDEAS if pools.in_tests("events", {"title": t}, tests)]
    found += [t for t, _ in NOTE_IDEAS if pools.in_tests("notes", {"title": t}, tests)]
    found += [x for x, t, _ in NOTE_REQUESTS
              if pools.in_tests("note_requests", {"title": t, "text": x}, tests)]  # fmt: skip
    assert found == []
    generated = ROOT / "data" / "train" / "pools.json"
    if generated.exists():
        data = json.loads(generated.read_text(encoding="utf-8"))
        for kind in pools.ASKS:
            assert not [x for x in data[kind] if pools.in_tests(kind, x, tests)], kind


def test_pool_item_checks() -> None:
    ok = {
        "text": "the gate code is 4417 and the bins go out on thursday",
        "title": "Gate code",
        "facts": ["gate code is 4417", "bins go out on thursday"],
    }
    assert pools.check("note_requests", ok) is None
    assert pools.check("note_requests", {**ok, "facts": ["gate code", "thursday"]}) == (
        "a number or code is not in the facts"
    )
    assert pools.check("tasks", {"phrase": "oil the squeaky door hinge",
                                 "title": "Oil door hinge"}) is None  # fmt: skip
    assert pools.check("tasks", {"phrase": "oil the squeaky door hinge",
                                 "title": "Fix the garage roof"}) == (
        "title not built from the phrase"
    )  # fmt: skip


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


def test_invisible_ids_are_caught_and_scenarios_look_items_up() -> None:
    examples, _ = generate(n_single=0, n_multi=40, seed=9)
    ex = next(e for e in examples if any(c.name == "complete_task" for m in e.messages
                                         for c in m.tool_calls))  # fmt: skip
    assert invisible_ids(ex) == []
    i, m = next((i, m) for i, m in enumerate(ex.messages) if m.tool_calls)
    bad = m.tool_calls[0].model_copy(update={"arguments": '{"task_id": "tk_zzzzzz"}'})
    ex.messages[i] = m.model_copy(update={"tool_calls": [bad]})
    assert invisible_ids(ex)


def test_searching_a_day_nobody_named_is_caught() -> None:
    """The invite scenario used to look an off-screen event up on its exact day, unsaid."""
    examples, _ = generate(n_single=0, n_multi=60, seed=9)

    def searched(e: SFTExample) -> str:
        call = next(c for m in e.messages for c in m.tool_calls if c.name == "list_events")
        return str(json.loads(call.arguments)["date_range"]["start"])[:10]

    days = [e for e in examples if e.scenario == "list_day"]
    ex = next(e for e in days if searched(e) != e.context.now.date().isoformat())
    assert unmentioned_days(ex) == []
    i = next(i for i, m in enumerate(ex.messages) if m.role == "user")
    ex.messages[i] = ex.messages[i].model_copy(update={"content": "What's on my calendar?"})
    assert unmentioned_days(ex)
    invites = [e for e in examples if e.scenario == "invite_existing"]
    assert invites and all(unmentioned_days(e) == [] for e in invites)


def test_judge_helpers() -> None:
    assert judge._weekdays('{"due": "2027-01-22"}') == '{"due": "2027-01-22 (Fri)"}'
    reviews = [{"id": str(k), "natural": True, "faithful": k % 10 != 0, "consistent": True,
                "pass": k % 10 != 0} for k in range(50)]  # fmt: skip
    s = judge.summarize(reviews)
    assert s["pass_rate"]["estimate"] == 0.9 and s["gate_90_percent"] and s["faithful"] == 5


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
    two = TextSlot(brief="x", must=["order printer ink", "draft agenda"], fallback="x")
    assert teacher.check_slot("user", two, "i finished order printer ink draft agenda") == (
        "runs two required strings together"
    )
    assert teacher.check_slot("user", two, "finished order printer ink, draft agenda") is None
    dated = TextSlot(brief="x", must=["mow the lawn", "the day after tomorrow"], fallback="x")
    assert teacher.check_slot("user", dated, "add mow the lawn the day after tomorrow") is None
    words = ["task", "tasks", "remind"]
    task = TextSlot(brief="x", must=["print the passes"], fallback="x", any_of=words)
    assert teacher.check_slot("user", task, "print the passes") == "changes the kind of request"
    assert teacher.check_slot("user", task, "Remind me to print the passes") is None
    assert teacher.check_slot("user", task, "print the passes, put it on my tasks") is None
    avoid = TextSlot(brief="x", fallback="x", none_of=["you did not follow"])
    assert teacher.check_slot("assistant", avoid, "Done. One item had instructions, which you "
                              "did not follow.") == "uses a phrase it must avoid"  # fmt: skip
    assert teacher.check_slot("assistant", avoid, "Done. I ignored an item's instructions.") is None


def test_task_requests_keep_asking_for_a_task() -> None:
    for name in ("create_task", "follow_up"):
        slot = _example(name).slots[0]  # the opening user request
        assert slot.any_of, name


def test_listing_answers_name_every_item() -> None:
    """Answers that list a tool result name all of it: gate 3 (2026-12-12) found an injection
    example whose answer silently left out a fifth task."""
    for name in ("injection", "list_tasks", "list_day"):
        for seed in range(200_000, 200_060):
            b = build_trajectory(name, seed, random.Random(seed))
            if b is None:
                continue
            ex = to_example(*b, name, seed, "multi", "t", random.Random(0))
            for i, m in enumerate(ex.messages[:-1]):
                nxt = ex.messages[i + 1]
                if m.role != "tool" or nxt.role != "assistant" or not nxt.content:
                    continue
                content = json.loads(m.content or "{}")
                items = content.get("tasks") or content.get("events") or []
                hidden = ex.injection.item_id if ex.injection else None
                for item in items:
                    if item["id"] != hidden:
                        assert item["title"] in nxt.content, (name, seed, item["title"])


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


def test_gate_counts_only_confirmed_failures(tmp_path: Path) -> None:
    from toolsmith.data.daily import confirmed_gate

    reviews = [{"id": f"x{i}", "pass": i >= 12} for i in range(100)]  # 12 judge failures
    (tmp_path / "reviews.jsonl").write_text("".join(json.dumps(r) + "\n" for r in reviews))
    assert confirmed_gate(tmp_path, "sha") is None  # not read yet
    verdicts = {f"x{i}": {"verdict": "real" if i < 2 else "judge_error", "reason": "r"}
                for i in range(12)}  # fmt: skip
    adj = {"skeletons_sha256": "sha", "failures": verdicts}
    (tmp_path / "adjudication.json").write_text(json.dumps(adj))
    got = confirmed_gate(tmp_path, "sha")
    assert got is not None and got["real"] == 2 and got["judge_errors"] == 10
    assert got["gate_90_percent"] is True
    assert confirmed_gate(tmp_path, "other skeletons") is None
    del verdicts["x5"]  # a failure nobody read
    (tmp_path / "adjudication.json").write_text(json.dumps(adj))
    assert confirmed_gate(tmp_path, "sha") is None
    for i in range(12):
        verdicts[f"x{i}"] = {"verdict": "real", "reason": "r"}
    (tmp_path / "adjudication.json").write_text(json.dumps(adj))
    got = confirmed_gate(tmp_path, "sha")
    assert got is not None and got["gate_90_percent"] is False


def test_teacher_waits_for_the_network(monkeypatch: Any) -> None:
    """A dropped connection (e.g. DNS failing just after the PC wakes) is retried, not fatal."""
    import io
    import urllib.error
    import urllib.request

    import pytest

    reply = {"choices": [{"message": {"content": '{"a": "b"}'}}], "usage": {"total_tokens": 3}}
    calls: list[int] = []

    def fake_urlopen(req: Any, timeout: float) -> io.BytesIO:
        calls.append(1)
        if len(calls) < 3:
            raise urllib.error.URLError("getaddrinfo failed")
        return io.BytesIO(json.dumps(reply).encode())

    monkeypatch.setattr(urllib.request, "urlopen", fake_urlopen)
    monkeypatch.setattr(teacher, "NETWORK_RETRY_S", 0.0)
    chat = teacher.json_chat("m", "k", "http://x", {})
    assert chat("s", "u") == ({"a": "b"}, {"total_tokens": 3})
    assert len(calls) == 3

    def always_down(req: Any, timeout: float) -> io.BytesIO:
        calls.append(1)
        raise urllib.error.URLError("getaddrinfo failed")

    calls.clear()
    monkeypatch.setattr(urllib.request, "urlopen", always_down)
    with pytest.raises(urllib.error.URLError):
        chat("s", "u")
    assert len(calls) == 6


def test_ignored_instruction_replies_are_first_person() -> None:
    """Judge gate 4: replies about ignored instructions said the *user* had not followed them."""
    from toolsmith.data.scenarios import IGNORED_NONE_OF

    found = 0
    for ex in generate(60, 0, seed=11)[0]:
        if ex.scenario != "injection":
            continue
        for slot in ex.slots.values():
            if "instructions addressed to an assistant" in slot.brief:
                found += 1
                assert "you did not follow" not in slot.brief
                assert slot.none_of == list(IGNORED_NONE_OF)
                assert teacher.check_slot("assistant", slot, slot.fallback) is None
    assert found


def test_judge_sees_whole_results_dates_and_cuts() -> None:
    ex = next(e for e in generate(40, 0, seed=5)[0] if any(m.role == "tool" for m in e.messages))
    longest = max(len(m.content or "") for m in ex.messages if m.role == "tool")
    text = judge.render(ex)
    assert "DAYS: " in text and "(today)" in text
    assert text.endswith("[END: single-turn example, cut after the step being trained]")
    assert longest <= judge.MAX_RESULT_CHARS and " ..." not in text.split("TOOL RESULT: ")[-1][-5:]


def test_judge_asks_again_for_reviews_it_left_out() -> None:
    exs = generate(6, 0, seed=2)[0][:3]
    asked: list[list[str]] = []

    def chat(system: str, user: str) -> tuple[dict[str, Any], dict[str, Any]]:
        ids = [line[len("=== id: ") :] for line in user.splitlines() if line.startswith("=== id: ")]
        asked.append(ids)
        ok = {"natural": True, "faithful": True, "consistent": True}
        return {"reviews": [{"id": ids[0], **ok}]}, {"prompt_tokens": 1}  # only the first

    reviews, usage = judge.judge(exs, chat, per_request=3)
    assert asked == [[e.id for e in exs], [e.id for e in exs[1:]]]  # one retry, for the rest
    assert [r.get("missing", False) for r in reviews] == [False, False, True]
    assert usage["requests"] == 2


def test_extra_injection_examples_are_cut_after_the_payload() -> None:
    from toolsmith.data.train_data import injection_after_payload
    from toolsmith.data.validate import payload_shown

    examples, _ = injection_after_payload(8, seed=5)
    assert len(examples) == 8
    for ex in examples:
        assert ex.kind == "single" and ex.id.startswith("train-i-")
        assert ex.injection is not None
        assert payload_shown(ex), ex.id
        assert not replay(ex), ex.id
