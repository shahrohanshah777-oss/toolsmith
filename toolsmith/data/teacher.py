"""Teacher stage (Phase 4): an open-weight model rewrites the template wording of SFT skeletons.

    python -m toolsmith.data.teacher --in data/train/skeletons.jsonl --out data/train/sft.jsonl

Only `TextSlot` messages change: user messages and short assistant replies. Tool calls and tool
results are untouched, so the targets stay correct by construction. Many slots go in one request
(`--batch`), which keeps the token cost per example low.

Every rewritten slot is checked; a slot that fails keeps its template text, and the reason is
counted (`--out` sidecar `*.rejections.json`):
- the strings in `must` appear verbatim (case-insensitive); questions end with "?";
- at least one word of `any_of`, if given (keeps "add a task to X" a request for a task);
- no new facts: every number, weekday and month name in the text also appears in the brief;
- length limits, and no talk of briefs, personas or datasets;
- the whole example then replays in the simulator (`toolsmith.data.sft.replay`), which also
  checks that a "yes" still reads as a clear confirmation.

Resumable: finished examples are appended to `--out` and skipped on the next run. The run stops
cleanly (exit code 2) when the daily quota is used up. Token use per request is appended to
`--usage` for `docs/compute_log.md`.
"""

from __future__ import annotations

import argparse
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from collections import Counter
from collections.abc import Callable
from datetime import datetime
from pathlib import Path
from typing import Any

from toolsmith.data.sft import SFTExample, TextSlot, has_any_word, replay
from toolsmith.eval.cli import RateLimiter

TEACHER_PROMPT = """You write chat messages for a training set of Planner, a calendar, tasks and \
notes app with a built-in AI assistant. Each input item is one message to write.

- role "user": the person using the app, typing to their assistant: asking for something, \
answering a question, agreeing or declining. Write in the first person ("I", "my"), in the \
item's persona. The brief speaks to you as the user ("you finished X" means write "I finished \
X"). Never sound like the assistant.
- role "assistant": the app's assistant replying to the user: friendly plain text, one or two \
short sentences, no markdown, no emoji. If "question" is true, end with a question mark.

Rules for every item:
- Say what the brief says and nothing more. Do not add names, dates, times, numbers, places or \
other details that are not in the brief.
- Include every string in "must" exactly as written (letter case may differ).
- If "use_one_of" is given, use at least one of those words.
- If "avoid" is given, use none of those phrases.
- Vary the wording; do not start every message the same way.
- Never mention briefs, personas, rules or examples.

Return JSON only: {"items": [{"id": "<id>", "text": "<message>"}]} with one entry per input item \
and the same ids."""

WEEKDAYS = ["monday", "tuesday", "wednesday", "thursday", "friday", "saturday", "sunday"]
MONTHS = ["january", "february", "march", "april", "may", "june", "july", "august", "september",
          "october", "november", "december"]  # fmt: skip
META_WORDS = re.compile(r"\b(brief|persona|dataset|training example)s?\b", re.IGNORECASE)
MAX_LEN = {"user": 300, "assistant": 400}


def _facts(text: str) -> set[str]:
    """Numbers, weekday and month names: details the teacher must not invent."""
    low = text.casefold()
    words = set(re.findall(r"[a-z]+", low))
    return set(re.findall(r"\d+", low)) | (words & set(WEEKDAYS)) | (words & set(MONTHS))


# Relative days and durations without digits ("the day after tomorrow", "half an hour").
TIME_PHRASE = re.compile(r"\b(today|tomorrow|tonight|week|month|hours?|minutes?)\b", re.I)


# Curly quotes and dashes (by code point, to keep this file ASCII) -> ASCII.
QUOTES = str.maketrans({chr(0x2018): "'", chr(0x2019): "'", chr(0x201C): '"',
                        chr(0x201D): '"', chr(0x2013): "-", chr(0x2014): "-"})  # fmt: skip


def normalize(text: str) -> str:
    """Curly quotes and dashes to ASCII, so `must` strings like "Lena's" still match."""
    return text.translate(QUOTES).strip()


def _run_together(must: list[str], low: str) -> bool:
    """Two multi-word names (titles, phrases) with only spaces between them, which reads as one
    item: "i finished order printer ink draft agenda" (judge gate 2). Dates, times and
    durations may follow a name directly ("mow the lawn the day after tomorrow")."""
    long = [m.casefold() for m in must
            if " " in m.strip() and not _facts(m) and not TIME_PHRASE.search(m)]  # fmt: skip
    return any(
        re.search(re.escape(a) + r"\s+" + re.escape(b), low) for a in long for b in long if a != b
    )


def check_slot(role: str, slot: TextSlot, text: str) -> str | None:
    """Why the rewritten text cannot be used, or None if it can."""
    low = text.casefold()
    if not text:
        return "empty"
    if len(text) > MAX_LEN[role]:
        return "too long"
    missing = [m for m in slot.must if m.casefold() not in low]
    if missing:
        return "missing a required string"
    if _run_together(slot.must, low):
        return "runs two required strings together"
    if slot.any_of and not has_any_word(text, slot.any_of):
        return "changes the kind of request"
    if any(x.casefold() in low for x in slot.none_of):
        return "uses a phrase it must avoid"
    if slot.ask and not text.rstrip().endswith("?"):
        return "not a question"
    if _facts(text) - _facts(" ".join([slot.brief, *slot.must])):
        return "adds a number, weekday or month"
    if META_WORDS.search(text):
        return "talks about the task"
    return None


def slot_items(ex: SFTExample) -> list[dict[str, Any]]:
    items = []
    for i, slot in sorted(ex.slots.items()):
        role = ex.messages[i].role
        item: dict[str, Any] = {"id": f"{ex.id}#{i}", "role": role, "brief": slot.brief}
        if role == "user":
            item["persona"] = ex.persona
        if slot.must:
            item["must"] = slot.must
        if slot.any_of:
            item["use_one_of"] = slot.any_of
        if slot.none_of:
            item["avoid"] = slot.none_of
        if slot.ask:
            item["question"] = True
        items.append(item)
    return items


def apply(ex: SFTExample, texts: dict[str, str], source: str, rejected: Counter[str]) -> SFTExample:
    """The example with every usable rewritten slot applied (failed slots keep the template)."""
    new = ex.model_copy(deep=True)
    used = 0
    for i, slot in new.slots.items():
        text = normalize(texts.get(f"{ex.id}#{i}", ""))
        reason = check_slot(new.messages[i].role, slot, text)
        if reason:
            rejected[f"slot: {reason}"] += 1
            continue
        new.messages[i] = new.messages[i].model_copy(update={"content": text})
        used += 1
    problems = replay(new)
    if problems:
        rejected["example: replay failed, template kept"] += 1
        return ex
    rejected["slot: accepted"] += used
    if used:
        new.text_source = source if used == len(new.slots) else f"{source} (partial)"
    return new


class QuotaExhaustedError(Exception):
    pass


# Sends one batch of slot items; returns ({item id: text}, the API's usage record).
Complete = Callable[[list[dict[str, Any]]], tuple[dict[str, str], dict[str, Any]]]


# Sends (system prompt, user message) in JSON mode; returns (parsed JSON object, usage record).
JsonChat = Callable[[str, str], tuple[dict[str, Any], dict[str, Any]]]
NETWORK_RETRY_S = 30.0  # wait between attempts when there is no connection (5 retries)


def json_chat(model: str, api_key: str, endpoint: str, extra: dict[str, Any]) -> JsonChat:
    """A `JsonChat` for an OpenAI-compatible endpoint (Groq), with retries on transient errors
    and `QuotaExhaustedError` once the daily quota is used up."""

    def chat(system: str, user: str) -> tuple[dict[str, Any], dict[str, Any]]:
        body = {
            "model": model,
            "messages": [{"role": "system", "content": system},
                         {"role": "user", "content": user}],
            "response_format": {"type": "json_object"},
            "temperature": 1.0,
            "max_tokens": 8192,
            **extra,
        }  # fmt: skip
        req = urllib.request.Request(
            f"{endpoint}/chat/completions", data=json.dumps(body).encode(),
            headers={"Authorization": f"Bearer {api_key}", "Content-Type": "application/json",
                     "User-Agent": "toolsmith-data"},
        )  # fmt: skip
        for attempt in range(6):
            try:
                with urllib.request.urlopen(req, timeout=120) as r:
                    data = json.load(r)
                break
            except urllib.error.HTTPError as e:
                msg = e.read().decode(errors="replace")
                if e.code == 429 and ("per day" in msg or "(TPD)" in msg or "(RPD)" in msg):
                    raise QuotaExhaustedError(msg[:300]) from None
                if e.code == 400 and "json_validate_failed" in msg:
                    return {}, {}  # the model broke JSON mode: the caller keeps its fallback
                if e.code in (429, 500, 502, 503) and attempt < 5:
                    time.sleep(float(e.headers.get("retry-after") or 2**attempt))
                    continue
                raise
            except (urllib.error.URLError, TimeoutError, ConnectionError):
                # No connection: on 2026-12-13 the PC woke from sleep mid-run and the next
                # request failed its DNS lookup before Wi-Fi was back. Wait for the network.
                if attempt < 5:
                    time.sleep(NETWORK_RETRY_S)
                    continue
                raise
        try:
            parsed = json.loads(data["choices"][0]["message"].get("content") or "{}")
        except json.JSONDecodeError:
            parsed = {}
        return (parsed if isinstance(parsed, dict) else {}), data.get("usage", {})

    return chat


def groq_complete(model: str, api_key: str, endpoint: str, extra: dict[str, Any]) -> Complete:
    """A `Complete` that sends slot items to the teacher with `TEACHER_PROMPT`."""
    chat = json_chat(model, api_key, endpoint, extra)

    def complete(items: list[dict[str, Any]]) -> tuple[dict[str, str], dict[str, Any]]:
        parsed, usage = chat(TEACHER_PROMPT, json.dumps(items, ensure_ascii=False))
        try:
            texts = {str(x["id"]): str(x["text"]) for x in parsed.get("items", [])}
        except (KeyError, TypeError, AttributeError):
            texts = {}
        return texts, usage

    return complete


def run(
    src: Path, out: Path, complete: Complete, source: str, batch: int, limit: int | None,
    usage_log: Path | None, tpm: int | None,
) -> int:  # fmt: skip
    lines = src.read_text(encoding="utf-8").splitlines()
    examples = [SFTExample.model_validate_json(line) for line in lines if line.strip()]
    done: set[str] = set()
    if out.exists():
        done = {json.loads(line)["id"] for line in out.read_text(encoding="utf-8").splitlines()
                if line.strip()}  # fmt: skip
    todo = [ex for ex in examples if ex.id not in done][:limit]
    rej_path = out.with_suffix(".rejections.json")
    rejected: Counter[str] = Counter(
        json.loads(rej_path.read_text(encoding="utf-8")) if rej_path.exists() else {}
    )
    limiter = RateLimiter(rpm=None, tpm=tpm) if tpm else None
    out.parent.mkdir(parents=True, exist_ok=True)
    code = 0
    i = 0
    while i < len(todo):
        group: list[SFTExample] = []
        items: list[dict[str, Any]] = []
        while i < len(todo) and (not items or len(items) + len(todo[i].slots) <= batch):
            group.append(todo[i])
            items += slot_items(todo[i])
            i += 1
        if limiter:
            limiter.wait()
        t0 = time.time()
        try:
            texts, usage = complete(items)
        except QuotaExhaustedError as e:
            print(f"daily quota used up: {e}", file=sys.stderr)
            code = 2
            break
        if limiter:
            limiter.record(int(usage.get("total_tokens", 0)))
        rejected["slot: missing from the reply"] += sum(1 for it in items if it["id"] not in texts)
        with out.open("a", encoding="utf-8", newline="\n") as f:
            for ex in group:
                f.write(apply(ex, texts, source, rejected).model_dump_json(exclude_defaults=True)
                        + "\n")  # fmt: skip
        if usage_log:
            with usage_log.open("a", encoding="utf-8") as f:
                f.write(json.dumps({
                    "at": datetime.now().astimezone().isoformat(timespec="seconds"),
                    "source": source, "examples": len(group), "slots": len(items),
                    "prompt_tokens": usage.get("prompt_tokens"),
                    "completion_tokens": usage.get("completion_tokens"),
                    "reasoning_tokens": (usage.get("completion_tokens_details") or {})
                    .get("reasoning_tokens"),
                    "seconds": round(time.time() - t0, 2),
                }) + "\n")  # fmt: skip
        rej_path.write_text(json.dumps(dict(rejected.most_common()), indent=1) + "\n")
        print(f"{len(done) + i}/{len(examples)} examples", flush=True)
    return code


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--in", dest="src", type=Path, required=True)
    p.add_argument("--out", type=Path, required=True)
    p.add_argument("--model", default="openai/gpt-oss-20b")
    p.add_argument("--endpoint", default="https://api.groq.com/openai/v1")
    p.add_argument("--api-key-env", default="GROQ_API_KEY")
    p.add_argument("--extra-body", default='{"reasoning_effort": "low"}')
    p.add_argument("--batch", type=int, default=30, help="slots per request")
    p.add_argument("--limit", type=int, default=None, help="examples this run")
    p.add_argument("--tpm", type=int, default=7000)
    p.add_argument("--usage", type=Path, default=None, help="token log (JSONL)")
    p.add_argument("--dry-run", action="store_true", help="no teacher: keep template wording")
    args = p.parse_args(argv)
    if args.dry_run:  # smoke mode: the skeletons, unchanged
        lines = args.src.read_text(encoding="utf-8").splitlines()[: args.limit]
        args.out.parent.mkdir(parents=True, exist_ok=True)
        args.out.write_text("".join(line + "\n" for line in lines if line.strip()), "utf-8")
        return 0
    from toolsmith.eval.api_baseline import ROOT, load_dotenv

    load_dotenv(ROOT / ".env")
    key = os.environ.get(args.api_key_env)
    if not key:
        sys.exit(f"{args.api_key_env} is not set (add it to .env)")
    complete = groq_complete(args.model, key, args.endpoint, json.loads(args.extra_body))
    return run(args.src, args.out, complete, f"teacher:{args.model}", args.batch, args.limit,
               args.usage, args.tpm)  # fmt: skip


if __name__ == "__main__":
    sys.exit(main())
