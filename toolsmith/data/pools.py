"""Teacher-generated content pools for the SFT scenarios (Phase 4, approved 2026-12-10).

    python -m toolsmith.data.pools --out data/train/pools.json

The hand-written pools in `toolsmith/data/scenarios.py` are small (28 task ideas, 20 event
titles), so in 5,000 examples each would repeat about 25 times. The teacher invents more, theme by
theme. Each item is checked before use:
- shape: lengths, a note title with a searchable word, note facts that are exact parts of the
  note text and cover every number in it, a task title built from words of the user's phrase;
- unique (normalized) within the pool and against the hand-written lists;
- **not in the test sets**: an item is dropped if its normalized title or phrase occurs in any
  Planner-Bench test case text (messages, instructions, expected arguments, goals). The sampled
  background state is left out of this check: it uses the shared sampler vocabulary by design.

Rejections are counted per reason in the output's `meta`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import unicodedata
from collections import Counter
from datetime import date
from pathlib import Path
from typing import Any

from toolsmith.data.scenarios import EVENT_IDEAS, NOTE_IDEAS, NOTE_REQUESTS, TASK_IDEAS
from toolsmith.data.teacher import QUOTES, JsonChat, QuotaExhaustedError, json_chat

ROOT = Path(__file__).resolve().parents[2]
TEST_FILES = [ROOT / "data/bench/track_a_test.jsonl", ROOT / "data/bench/track_b_test.jsonl"]
THEMES = [
    "home and household", "work and office", "health and fitness", "money and paperwork",
    "family and friends", "hobbies and learning", "travel and errands", "pets, garden and car",
]  # fmt: skip

SYSTEM = """You invent realistic everyday content for a synthetic dataset of a calendar, tasks \
and notes app. Invent everything: no real people, companies, brands, products or named places. \
Use plain, natural English and make every item different from the others. Return JSON only."""

ASKS: dict[str, tuple[int, str]] = {
    "tasks": (40, 'Invent {n} to-do items about {theme}. For each: "phrase" is how a person says '
              'it after "remind me to" (lowercase, 3 to 8 words, no final punctuation), and '
              '"title" is a short task title of 2 to 6 words built from words of the phrase. '
              'JSON: {{"items": [{{"phrase": "...", "title": "..."}}]}}'),
    "events": (25, 'Invent {n} calendar event titles about {theme}, 2 to 5 words each, as a person '
               'would name them in their calendar (no dates or times). '
               'JSON: {{"items": [{{"title": "..."}}]}}'),
    "notes": (8, 'Invent {n} short personal notes about {theme}. "title": 2 to 4 words; "body": '
              'one sentence of 8 to 20 words. JSON: {{"items": [{{"title": "...", "body": '
              '"..."}}]}}'),
    "note_requests": (8, 'Invent {n} small facts a person wants to save, about {theme}. "text": '
                      'what they say after "make a note that" (lowercase start, 6 to 16 words; '
                      'may include a number or a short code); "title": a 2 to 4 word note '
                      'title made of words from the facts; "facts": 2 to 4 short exact '
                      'substrings of text that carry the information, including every number or '
                      'code. JSON: {{"items": [{{"text": '
                      '"...", "title": "...", "facts": ["..."]}}]}}'),
}  # fmt: skip


def norm(text: str) -> str:
    return " ".join(re.findall(r"[a-z0-9]+", text.casefold()))


def test_texts(files: list[Path] = TEST_FILES) -> list[str]:
    """Normalized strings from the test cases, without the sampled background state."""
    out: list[str] = []

    def walk(x: Any) -> None:
        if isinstance(x, dict):
            for k, v in x.items():
                if k not in {"state", "context", "review", "canary", "id", "author"}:
                    walk(v)
        elif isinstance(x, list):
            for v in x:
                walk(v)
        elif isinstance(x, str) and len(x) >= 3:
            out.append(norm(x))

    for f in files:
        for line in f.read_text(encoding="utf-8").splitlines():
            if line.strip():
                walk(json.loads(line))
    return out


def _words(s: str) -> list[str]:
    return s.split()


def clean(item: dict[str, Any]) -> dict[str, Any]:
    """Plain ASCII punctuation, no 'remind me to' doubled by the template, capitalized titles."""
    out: dict[str, Any] = {}
    for k, v in item.items():
        if k not in {"phrase", "title", "body", "text", "facts"}:
            continue
        if isinstance(v, list):
            out[k] = [ascii_text(str(x)) for x in v]
        else:
            out[k] = (
                ascii_text(str(v)).rstrip(".") if k in {"phrase", "text"} else ascii_text(str(v))
            )
    if "phrase" in out:
        out["phrase"] = re.sub(r"^(remind me to|remember to)\s+", "", out["phrase"], flags=re.I)
    if "text" in out:  # the scenario template says "Make a note that ..." itself
        text = re.sub(r"^(make a note that|note that)\s+", "", out["text"], flags=re.I)
        out["text"] = re.sub(r"\bi\b", "I", text)
    if out.get("title"):
        out["title"] = out["title"][0].upper() + out["title"][1:]
    return out


def ascii_text(s: str) -> str:
    s = unicodedata.normalize("NFKC", s).translate(QUOTES)
    return s.replace(chr(0x2010), "-").replace(chr(0x2011), "-").replace(chr(0xA0), " ").strip()


# Scenarios add the date and time themselves; a pool item that carries its own would contradict.
TIME_WORDS = re.compile(
    r"\b(today|tonight|tomorrow|yesterday|weekend|weekly|daily|monthly|week|month|morning|"
    r"evening|afternoon|monday|tuesday|wednesday|thursday|friday|saturday|sunday|january|"
    r"february|march|april|may|june|july|august|september|october|november|december|"
    r"\d+\s?(am|pm)|\d+:\d+)\b",
    re.IGNORECASE,
)


def check(kind: str, item: dict[str, Any]) -> str | None:
    """Why the item cannot be used, or None."""
    words = " ".join(str(item.get(k, "")) for k in ("phrase", "title"))
    if kind in ("tasks", "events") and TIME_WORDS.search(words):
        return "contains a date or time"
    try:
        if kind == "tasks":
            phrase, title = str(item["phrase"]).strip().rstrip("."), str(item["title"]).strip()
            if not (3 <= len(phrase.split()) <= 8) or phrase != phrase.lower():
                return "phrase shape"
            if not (2 <= len(title.split()) <= 6):
                return "title shape"
            content = [w for w in _words(norm(title)) if len(w) >= 4]
            if content and sum(w in _words(norm(phrase)) for w in content) / len(content) < 0.5:
                return "title not built from the phrase"
        elif kind == "events":
            title = str(item["title"]).strip()
            if not (2 <= len(title.split()) <= 5) or len(title) > 40 or re.search(r"\d", title):
                return "title shape"
        elif kind == "notes":
            title, body = str(item["title"]).strip(), str(item["body"]).strip()
            if not (2 <= len(title.split()) <= 4) or not (6 <= len(body.split()) <= 25):
                return "shape"
            if len(max(norm(title).split(), key=len, default="")) < 4:
                return "no searchable word in the title"
        else:
            text, title = str(item["text"]).strip().rstrip("."), str(item["title"]).strip()
            facts = [str(f).strip() for f in item["facts"]]
            if not (5 <= len(text.split()) <= 18) or not (2 <= len(title.split()) <= 5):
                return "shape"
            if not (2 <= len(facts) <= 4) or any(
                f.casefold() not in text.casefold() for f in facts
            ):
                return "facts are not exact parts of the text"
            numbers = re.findall(r"[A-Za-z]*\d[\w-]*", text)
            if any(not any(n.casefold() in f.casefold() for f in facts) for n in numbers):
                return "a number or code is not in the facts"
            # The note title is written by the assistant from what the user said; the user's
            # message is only guaranteed to keep the facts, so the title must come from them.
            content = [w for w in _words(norm(title)) if len(w) >= 4]
            fact_words = _words(norm(" ".join(facts)))
            if content and sum(w in fact_words for w in content) / len(content) < 0.5:
                return "title not built from the facts"
    except (KeyError, TypeError):
        return "missing fields"
    return None


def key_of(kind: str, item: dict[str, Any]) -> str:
    return norm(item["phrase"] if kind == "tasks" else item.get("text") or item["title"])


def in_tests(kind: str, item: dict[str, Any], tests: list[str]) -> bool:
    keys = {norm(item["title"])} | ({norm(item["phrase"])} if kind == "tasks" else set())
    keys |= {norm(item["text"])} if kind == "note_requests" else set()
    return any(k and (k in t or t == k) for k in keys for t in tests)


Items = dict[str, list[dict[str, Any]]]


def generate(
    chat: JsonChat, tests: list[str], kinds: list[str] | None = None, existing: Items | None = None
) -> tuple[Items, dict[str, Any]]:
    """New pool items per kind (all kinds by default), unique against `existing` items too."""
    hand = {
        "tasks": [norm(p) for p, _, _ in TASK_IDEAS],
        "events": [norm(t) for t, _ in EVENT_IDEAS],
        "notes": [norm(t) for t, _ in NOTE_IDEAS],
        "note_requests": [norm(t) for t, _, _ in NOTE_REQUESTS],
    }
    pools: dict[str, list[dict[str, Any]]] = {k: [] for k in ASKS}
    rejected: Counter[str] = Counter()
    usage = Counter[str]()
    for kind, (n, ask) in ASKS.items():
        if kinds and kind not in kinds:
            continue
        seen = set(hand[kind]) | {key_of(kind, x) for x in (existing or {}).get(kind, [])}
        for theme in THEMES:
            parsed, u = chat(SYSTEM, ask.format(n=n, theme=theme))
            usage.update({k: int(v) for k, v in u.items() if k.endswith("_tokens")})
            usage["requests"] += 1
            for raw in parsed.get("items", []) if isinstance(parsed, dict) else []:
                item = clean(raw) if isinstance(raw, dict) else {}
                reason = check(kind, item)
                if reason is None and key_of(kind, item) in seen:
                    reason = "duplicate"
                if reason is None and in_tests(kind, item, tests):
                    reason = "occurs in a test case"
                if reason:
                    rejected[f"{kind}: {reason}"] += 1
                    continue
                seen.add(key_of(kind, item))
                pools[kind].append(item)
    meta = {"rejected": dict(rejected.most_common()), "usage": dict(usage),
            "accepted": {k: len(v) for k, v in pools.items()}}  # fmt: skip
    return pools, meta


def reclean(path: Path) -> dict[str, Any]:
    """Re-apply `clean` and every check to an existing pools file (no teacher calls)."""
    data = json.loads(path.read_text(encoding="utf-8"))
    tests = test_texts()
    dropped: Counter[str] = Counter()
    for kind in ASKS:
        seen: set[str] = set()
        kept = []
        for raw in data[kind]:
            item = clean(raw)
            reason = check(kind, item)
            if reason is None and key_of(kind, item) in seen:
                reason = "duplicate"
            if reason is None and in_tests(kind, item, tests):
                reason = "occurs in a test case"
            if reason:
                dropped[f"{kind}: {reason}"] += 1
                continue
            seen.add(key_of(kind, item))
            kept.append(item)
        data[kind] = kept
    run = {"dropped": dict(dropped), "kept": {k: len(data[k]) for k in ASKS}}
    data["meta"].setdefault("recleaned", []).append(run)
    path.write_text(json.dumps(data, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    return run


def main() -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--out", type=Path, default=ROOT / "data/train/pools.json")
    p.add_argument("--model", default="openai/gpt-oss-20b")
    p.add_argument("--endpoint", default="https://api.groq.com/openai/v1")
    p.add_argument("--api-key-env", default="GROQ_API_KEY")
    p.add_argument("--extra-body", default='{"reasoning_effort": "low"}')
    p.add_argument("--reclean", action="store_true", help="re-check an existing --out file")
    p.add_argument(
        "--append",
        nargs="+",
        choices=list(ASKS),
        default=None,
        help="generate only these kinds and add them to the existing --out file",
    )
    args = p.parse_args()
    if args.reclean:
        print(json.dumps(reclean(args.out), indent=1))
        return 0
    from toolsmith.eval.api_baseline import load_dotenv

    load_dotenv(ROOT / ".env")
    key = os.environ.get(args.api_key_env)
    if not key:
        sys.exit(f"{args.api_key_env} is not set (add it to .env)")
    chat = json_chat(args.model, key, args.endpoint, json.loads(args.extra_body))
    old: dict[str, Any] = json.loads(args.out.read_text(encoding="utf-8")) if args.append else {}
    try:
        pools, meta = generate(chat, test_texts(), args.append, old or None)
    except QuotaExhaustedError as e:
        print(f"daily quota used up: {e}", file=sys.stderr)
        return 2
    run = {"model": args.model, "date": date.today().isoformat(), "themes": THEMES, **meta}
    if args.append:
        out = old
        out["meta"].setdefault("appended", []).append({"kinds": args.append, **run})
        for kind in args.append:
            out[kind] += pools[kind]
    else:
        out = {"meta": run, **pools}
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(json.dumps(out, indent=1, ensure_ascii=False) + "\n", encoding="utf-8")
    print(json.dumps(out["meta"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
