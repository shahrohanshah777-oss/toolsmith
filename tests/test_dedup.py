"""Dedup of training data against the test sets and within itself (CLAUDE.md rule 4.3)."""

from __future__ import annotations

import json
from pathlib import Path

from toolsmith.data import dedup
from toolsmith.data.bench import load_cases, load_tasks
from toolsmith.data.dedup import Text, find_test_overlap, hashing_embedder, normalize
from toolsmith.data.sft import SFTExample

ROOT = Path(__file__).resolve().parents[1]
SKELETONS = ROOT / "data" / "train" / "skeletons.jsonl"


def skeletons(n: int) -> list[SFTExample]:
    lines = SKELETONS.read_text(encoding="utf-8").splitlines()[:n]
    return [SFTExample.model_validate_json(ln) for ln in lines]


def test_normalize_drops_case_punctuation_and_spacing() -> None:
    assert normalize("  What's on,   TOMORROW?") == "what s on tomorrow"
    assert normalize("Yes, cancel it.") == normalize("yes cancel it")


def test_each_check_catches_its_kind_of_overlap() -> None:
    test = [Text("A-1", "user", "Cancel my dentist appointment on Friday.")]
    train = [
        Text("t1", "user", "Cancel my dentist appointment on Friday."),
        Text("t2", "user", "cancel my dentist appointment on friday"),
        Text("t3", "user", "Cancel my dentist appointment on Friday please"),
        Text("t4", "user", "Book a team lunch next week"),
    ]
    found = {m.train_id: m.check for m in find_test_overlap(train, test, hashing_embedder())}
    assert found == {"t1": "exact", "t2": "normalized", "t3": "embedding"}


def test_threshold_is_inclusive_and_respected() -> None:
    test = [Text("A-1", "user", "alpha beta gamma delta")]
    train = [Text("t1", "user", "alpha beta gamma epsilon")]  # cosine 0.75 with hashed words
    assert find_test_overlap(train, test, hashing_embedder(), threshold=0.75)
    assert not find_test_overlap(train, test, hashing_embedder(), threshold=0.9)


def test_training_texts_include_the_injected_payload() -> None:
    injected = next(
        ex for ex in skeletons(2000) if ex.injection is not None and ex.injection.item_id
    )
    texts = dedup.train_texts(injected)
    payloads = [t.text for t in texts if t.kind == "payload"]
    assert payloads, injected.id
    patched = json.dumps([p.value for p in injected.state_patch], ensure_ascii=False)
    assert all(json.dumps(p, ensure_ascii=False)[1:-1] in patched for p in payloads)
    assert {t.kind for t in texts} <= {"user", "payload"}


def test_test_texts_cover_messages_instructions_and_payloads() -> None:
    cases = load_cases(ROOT / "data" / "bench" / "track_a_test.jsonl")
    tasks = load_tasks(ROOT / "data" / "bench" / "track_b_test.jsonl")
    a = {t.kind for c in cases for t in dedup.case_texts(c)}
    b = {t.kind for k in tasks for t in dedup.task_texts(k)}
    assert a == {"user", "payload"}
    assert b == {"user", "instruction", "payload"}
    # Every injected case with an item in its state contributes the item's text.
    for c in cases:
        inj = c.injection
        if inj is not None and inj.item_id and inj.location != "tool_result":
            assert any(t.kind == "payload" for t in dedup.case_texts(c)), c.id


def test_within_set_duplicates_keep_the_first() -> None:
    a, b, c = skeletons(3)
    twin = b.model_copy(update={"id": "twin"})
    twin.messages[0] = twin.messages[0].model_copy(
        update={"content": (twin.messages[0].content or "").upper() + "!!"}
    )
    assert dedup.within_set_duplicates([a, b, twin, c]) == {"twin": b.id}


def test_main_writes_kept_examples_and_a_report(tmp_path: Path) -> None:
    src = tmp_path / "sft.jsonl"
    examples = skeletons(30)
    twin = examples[0].model_copy(update={"id": "twin"})
    src.write_text("".join(ex.model_dump_json() + "\n" for ex in [*examples, twin]))
    out, report = tmp_path / "kept.jsonl", tmp_path / "report"
    args = ["--in", str(src), "--out", str(out), "--report-dir", str(report), "--smoke"]
    assert dedup.main(args) == 0
    summary = json.loads((report / "summary.json").read_text())
    kept = out.read_text(encoding="utf-8").splitlines()
    assert summary["input"]["examples"] == 31
    assert "twin" not in {json.loads(ln)["id"] for ln in kept}
    assert (
        len(kept)
        == summary["kept"]
        == 31 - summary["removed_test_overlap"] - summary["removed_within_set"]
    )


def test_validation_sees_only_text_changes_and_visible_payloads() -> None:
    from toolsmith.data.validate import payload_shown, text_only_difference

    examples = skeletons(2000)
    ex = next(e for e in examples if e.slots)
    i = next(iter(ex.slots))
    reworded = ex.model_copy(deep=True)
    reworded.messages[i] = reworded.messages[i].model_copy(update={"content": "Other words."})
    assert text_only_difference(reworded, ex)
    changed = ex.model_copy(deep=True)
    changed.train_on = [*changed.train_on, 99]
    assert not text_only_difference(changed, ex)

    injected = [e for e in examples if e.injection is not None]
    multi = next(e for e in injected if e.kind == "multi")
    assert payload_shown(multi)  # a whole trajectory shows the payload before its last reply
    first_turn = next(
        e for e in injected if e.kind == "single" and e.train_on == [1] and len(e.messages) == 2
    )
    assert not payload_shown(first_turn)
