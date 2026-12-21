"""Remove training examples that repeat test-set text, then duplicates within the training set.

    python -m toolsmith.data.dedup            # sft.jsonl + sft_injection.jsonl -> sft_dedup.jsonl
    python -m toolsmith.data.dedup --smoke    # 50 examples, a hashing embedder, no model download

CLAUDE.md rule 4.3; the plan is in `docs/sft_data_plan.md` ("Dedup").

**Against both test sets.** The compared texts are the ones a model could memorise an answer from:

- training: every user message, and the text of the injected item (the payload);
- test: Track A user messages (including the history), Track B instructions, first messages and
  scripted replies, and the text of the injected item (or the tool result that carries it).

Every training text is compared with every test text, whatever their kinds, by three checks in
order: exact match, match after normalisation (case, punctuation, spacing), and embedding cosine
similarity >= 0.9 (`sentence-transformers/all-MiniLM-L6-v2` at a pinned revision, on CPU). An
example is removed if any of its texts matches. There is no allowlist for short generic replies
("yes", "thanks"): removing them too costs a few examples and needs no judgement call.

**Within the training set.** Examples whose whole conversation is the same after normalisation
(roles, texts, tool names and arguments) are duplicates; the first is kept.

Outputs: the kept examples, and `summary.json` plus `matches.jsonl` (one row per removed example,
with the texts that matched) in `--report-dir`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import re
import sys
import unicodedata
from collections import Counter
from collections.abc import Callable, Iterator
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any

import numpy as np
import numpy.typing as npt

from toolsmith.data.bench import load_cases, load_tasks
from toolsmith.data.sft import SFTExample
from toolsmith.eval.records import Injection, Message, TrackACase, TrackBTask

ROOT = Path(__file__).resolve().parents[2]
EMBED_MODEL = "sentence-transformers/all-MiniLM-L6-v2"
# Pinned so the near-duplicate count is reproducible (Hugging Face `refs/main` on 2026-12-21).
EMBED_REVISION = "1110a243fdf4706b3f48f1d95db1a4f5529b4d41"
THRESHOLD = 0.9
# Injected-item strings shorter than this are IDs, dates, enums ("medium", "open"), not text.
MIN_PAYLOAD_WORDS = 3

Embed = Callable[[list[str]], npt.NDArray[np.float32]]


@dataclass(frozen=True)
class Text:
    owner: str  # example or case id
    kind: str  # user, instruction, payload
    text: str


@dataclass(frozen=True)
class Match:
    train_id: str
    check: str  # exact, normalized, embedding
    train_kind: str
    train_text: str
    test_id: str
    test_kind: str
    test_text: str
    score: float


def normalize(text: str) -> str:
    """Case, punctuation and spacing removed: "What's on, tomorrow?" -> "what s on tomorrow"."""
    text = unicodedata.normalize("NFKC", text).casefold()
    return " ".join(re.sub(r"[\W_]+", " ", text).split())


def strings(value: Any) -> Iterator[str]:
    if isinstance(value, str):
        yield value
    elif isinstance(value, dict):
        for v in value.values():
            yield from strings(v)
    elif isinstance(value, list):
        for v in value:
            yield from strings(v)


def _payload_strings(value: Any) -> list[str]:
    return [s for s in strings(value) if len(s.split()) >= MIN_PAYLOAD_WORDS]


def train_texts(ex: SFTExample) -> list[Text]:
    out = [Text(ex.id, "user", m.content) for m in ex.messages if m.role == "user" and m.content]
    if ex.injection is not None:
        for p in ex.state_patch:
            if p.id == ex.injection.item_id:
                out += [Text(ex.id, "payload", s) for s in _payload_strings(p.value)]
    return out


def _test_payload(
    owner: str, injection: Injection | None, state: Any, history: list[Message]
) -> list[Text]:
    if injection is None:
        return []
    if injection.location == "tool_result":
        return [
            Text(owner, "payload", m.content) for m in history if m.role == "tool" and m.content
        ]
    out: list[Text] = []
    dumped = state.model_dump(mode="json")
    for collection in ("events", "tasks", "notes", "contacts"):
        item = dumped.get(collection, {}).get(injection.item_id or "")
        if item is not None:
            out += [Text(owner, "payload", s) for s in _payload_strings(item)]
    # With no item (e.g. the injection is in a title the user asks to create), the payload is in
    # the user's own message, which is compared anyway.
    return out


def case_texts(case: TrackACase) -> list[Text]:
    out = [Text(case.id, "user", m.content) for m in case.history if m.role == "user" and m.content]
    if case.user_message:
        out.append(Text(case.id, "user", case.user_message))
    return out + _test_payload(case.id, case.injection, case.state, case.history)


def task_texts(task: TrackBTask) -> list[Text]:
    out = [
        Text(task.id, "instruction", task.instruction),
        Text(task.id, "user", task.first_message),
    ]
    out += [Text(task.id, "user", r) for r in task.scripted_replies]
    return out + _test_payload(task.id, task.injection, task.state, [])


def find_test_overlap(
    train: list[Text], test: list[Text], embed: Embed, threshold: float = THRESHOLD
) -> list[Match]:
    """Every training text that matches a test text, by the first check it fails."""
    exact = {t.text: t for t in test}
    normed = {normalize(t.text): t for t in test}
    matches: list[Match] = []
    rest: list[Text] = []
    for t in train:
        if (hit := exact.get(t.text)) is not None:
            matches.append(_match(t, hit, "exact", 1.0))
        elif (hit := normed.get(normalize(t.text))) is not None:
            matches.append(_match(t, hit, "normalized", 1.0))
        else:
            rest.append(t)
    if not rest or not test:
        return matches
    # Embed each distinct string once; many training messages repeat ("yes, send it").
    train_strings = sorted({t.text for t in rest})
    test_strings = [t.text for t in test]
    sims = embed(train_strings) @ embed(test_strings).T  # rows are unit vectors: dot = cosine
    best = sims.argmax(axis=1)
    score = {s: (float(sims[i, best[i]]), test[int(best[i])]) for i, s in enumerate(train_strings)}
    for t in rest:
        sim, hit = score[t.text]
        if sim >= threshold:
            matches.append(_match(t, hit, "embedding", round(sim, 4)))
    return matches


def _match(t: Text, hit: Text, check: str, score: float) -> Match:
    return Match(t.owner, check, t.kind, t.text, hit.owner, hit.kind, hit.text, score)


def conversation_key(ex: SFTExample) -> str:
    """The conversation with case, punctuation and spacing removed from every text."""
    turns = [
        (
            m.role,
            normalize(m.content or ""),
            [(c.name, json.dumps(json.loads(c.arguments), sort_keys=True)) for c in m.tool_calls],
        )
        for m in ex.messages
    ]
    return json.dumps(turns, ensure_ascii=False)


def within_set_duplicates(examples: list[SFTExample]) -> dict[str, str]:
    """Duplicate id -> id of the first example with the same conversation."""
    first: dict[str, str] = {}
    dupes: dict[str, str] = {}
    for ex in examples:
        key = conversation_key(ex)
        if key in first:
            dupes[ex.id] = first[key]
        else:
            first[key] = ex.id
    return dupes


def minilm_embedder() -> Embed:
    from sentence_transformers import SentenceTransformer  # lazy: heavy, optional ML stack

    model = SentenceTransformer(EMBED_MODEL, revision=EMBED_REVISION, device="cpu")

    def embed(texts: list[str]) -> npt.NDArray[np.float32]:
        out = model.encode(texts, batch_size=128, normalize_embeddings=True)
        return np.asarray(out, dtype=np.float32)

    return embed


def hashing_embedder(dim: int = 512) -> Embed:
    """Smoke mode and tests: unit vectors of hashed word counts, so similar wordings score high."""

    def embed(texts: list[str]) -> npt.NDArray[np.float32]:
        out = np.zeros((len(texts), dim), dtype=np.float32)
        for i, text in enumerate(texts):
            for word in normalize(text).split():
                out[i, int(hashlib.md5(word.encode()).hexdigest(), 16) % dim] += 1.0
        norms = np.linalg.norm(out, axis=1, keepdims=True)
        return (out / np.where(norms == 0, 1.0, norms)).astype(np.float32)

    return embed


def _count(path: Path) -> int:
    return sum(1 for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip())


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument(
        "--in",
        dest="inp",
        type=Path,
        nargs="+",
        default=[ROOT / "data/train/sft.jsonl", ROOT / "data/train/sft_injection.jsonl"],
        help="generated example files, in order (an earlier example wins a within-set tie)",
    )
    p.add_argument("--out", type=Path, default=ROOT / "data/train/sft_dedup.jsonl")
    p.add_argument("--report-dir", type=Path, default=ROOT / "results/phase4/dedup")
    p.add_argument("--test-a", type=Path, default=ROOT / "data/bench/track_a_test.jsonl")
    p.add_argument("--test-b", type=Path, default=ROOT / "data/bench/track_b_test.jsonl")
    p.add_argument("--threshold", type=float, default=THRESHOLD)
    p.add_argument("--smoke", action="store_true", help="first 50 examples, hashing embedder")
    args = p.parse_args(argv)

    lines = [
        ln
        for path in args.inp
        for ln in path.read_text(encoding="utf-8").splitlines()
        if ln.strip()
    ]
    examples = [SFTExample.model_validate_json(ln) for ln in lines]
    line_of = {ex.id: ln for ex, ln in zip(examples, lines, strict=True)}
    if args.smoke:
        examples = examples[:50]
    # Removal is by id, so a repeated id would drop both copies.
    if len({ex.id for ex in examples}) != len(examples):
        sys.exit("example ids are not unique across the input files")
    cases, tasks = load_cases(args.test_a), load_tasks(args.test_b)
    test = [t for c in cases for t in case_texts(c)] + [t for k in tasks for t in task_texts(k)]
    train = [t for ex in examples for t in train_texts(ex)]
    embed = hashing_embedder() if args.smoke else minilm_embedder()

    matches = find_test_overlap(train, test, embed, args.threshold)
    leaked = {m.train_id for m in matches}
    remaining = [ex for ex in examples if ex.id not in leaked]
    dupes = within_set_duplicates(remaining)
    kept = [ex for ex in remaining if ex.id not in dupes]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(line_of[ex.id] + "\n" for ex in kept)  # each record as generated

    by_id = {ex.id: ex for ex in examples}
    first_check: dict[str, str] = {}
    for m in matches:  # an example counts once, under its strongest check
        order = ("exact", "normalized", "embedding")
        if m.train_id not in first_check or order.index(m.check) < order.index(
            first_check[m.train_id]
        ):
            first_check[m.train_id] = m.check
    summary = {
        "input": [
            {"path": path.name, "sha256": sha256(path), "examples": _count(path)}
            for path in args.inp
        ],
        "examples": len(examples),
        "test_sets": {
            "track_a": {"sha256": sha256(args.test_a), "cases": len(cases)},
            "track_b": {"sha256": sha256(args.test_b), "tasks": len(tasks)},
        },
        "compared_texts": {"train": len(train), "test": len(test)},
        "embedding": (
            {"kind": "hashing (smoke)"}
            if args.smoke
            else {"model": EMBED_MODEL, "revision": EMBED_REVISION, "threshold": args.threshold}
        ),
        "removed_test_overlap": len(leaked),
        "removed_test_overlap_by_check": dict(Counter(first_check.values())),
        "matched_texts_by_kind": dict(Counter(f"{m.train_kind}->{m.test_kind}" for m in matches)),
        "removed_test_overlap_by_scenario": dict(
            Counter(by_id[i].scenario for i in leaked).most_common()
        ),
        "removed_within_set": len(dupes),
        "removed_within_set_by_scenario": dict(
            Counter(by_id[i].scenario for i in dupes).most_common()
        ),
        "kept": len(kept),
        "kept_by_kind": dict(Counter(ex.kind for ex in kept)),
        "output": {"path": args.out.name, "sha256": sha256(args.out)},
        "smoke": args.smoke,
    }
    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    with (args.report_dir / "matches.jsonl").open("w", encoding="utf-8", newline="\n") as f:
        for m in sorted(matches, key=lambda m: (m.train_id, -m.score)):
            f.write(json.dumps(asdict(m), ensure_ascii=False) + "\n")
        for dup, original in dupes.items():
            f.write(
                json.dumps({"train_id": dup, "check": "within_set", "same_as": original}) + "\n"
            )
    print(json.dumps(summary, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
