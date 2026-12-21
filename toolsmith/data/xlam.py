"""A seeded, deduplicated sample of xLAM-60k in the OpenAI tool format, for the mix-in ablation.

    python -m toolsmith.data.xlam                # needs HF_TOKEN (gated dataset), writes the sample
    python -m toolsmith.data.xlam --ids-only     # also writes the committed ID list and summary

`Salesforce/xlam-function-calling-60k` (CC BY 4.0, gated on Hugging Face) pairs a query with the
tools offered and the calls that answer it. Each record becomes a two-message conversation, the
user's query and one assistant message with the calls (several for parallel calls), with the
record's tools as OpenAI function schemas. It is trained in the base model's native tool format
through the same chat template as Planner rows (`toolsmith.train.rows`), with no Planner system
prompt: these rows teach general tool calling, not the Planner app.

xLAM's parameter types are Python-style strings ("str, optional", "List[int]"). They map to JSON
Schema types; "optional" marks a parameter as not required. Records whose tools use a type with no
JSON Schema counterpart (`Callable[...]`) are skipped and counted.

The dataset is gated, so its text is not committed. The repository keeps the sampled IDs, the
dataset revision and the hash of the converted file (`results/phase5/xlam/`); the training notebook
rebuilds the file with the platform's `HF_TOKEN` secret. Queries are deduplicated against the
Planner-Bench test sets with the same checks as the Planner data (`toolsmith.data.dedup`).
"""

from __future__ import annotations

import argparse
import hashlib
import json
import os
import random
import re
import sys
from collections import Counter
from pathlib import Path
from typing import Any

ROOT = Path(__file__).resolve().parents[2]
REPO = "Salesforce/xlam-function-calling-60k"
FILE = "xlam_function_calling_60k.json"
REVISION = "26d14ebfe18b1f7b524bd39b404b50af5dc97866"  # Hugging Face, 2026-12-21

SCALARS = {"str": "string", "int": "integer", "float": "number", "bool": "boolean", "Any": None}


class UnsupportedTypeError(ValueError):
    """A parameter type with no JSON Schema counterpart."""


def json_type(spec: str) -> dict[str, Any]:
    """JSON Schema for an xLAM type string without its ", optional"/", default" suffixes."""
    spec = spec.strip()
    if spec in SCALARS:
        t = SCALARS[spec]
        return {} if t is None else {"type": t}
    if spec.lower() in ("list", "set") or spec in ("List", "Tuple", "tuple"):
        return {"type": "array"}
    if spec in ("Dict", "dict") or spec.startswith("Dict["):
        return {"type": "object"}
    m = re.fullmatch(r"(?:List|Tuple|Set)\[(.*)\]", spec)
    if m:
        inner = _split_top(m.group(1))
        if spec.startswith("Tuple") and len(inner) > 1:
            items = [json_type(x) for x in inner]
            same = all(i == items[0] for i in items)
            return {"type": "array", "items": items[0]} if same else {"type": "array"}
        return {"type": "array", "items": json_type(inner[0])}
    m = re.fullmatch(r"Union\[(.*)\]", spec)
    if m:
        kinds = {json_type(x).get("type") for x in _split_top(m.group(1))}
        if kinds <= {"integer", "number"}:
            return {"type": "number"}
        return {}
    raise UnsupportedTypeError(spec)


def _split_top(s: str) -> list[str]:
    """Split "A, B[C, D]" on top-level commas."""
    parts, depth, cur = [], 0, ""
    for ch in s:
        if ch == "[":
            depth += 1
        elif ch == "]":
            depth -= 1
        if ch == "," and depth == 0:
            parts.append(cur)
            cur = ""
        else:
            cur += ch
    return [p.strip() for p in [*parts, cur]]


def parse_type(raw: str) -> tuple[dict[str, Any], bool]:
    """(schema, optional) for an xLAM type such as "str, optional, default='en'"."""
    base, optional = raw, False
    parts = _split_top(raw)
    if len(parts) > 1:
        base = parts[0]
        optional = any(p == "optional" or p.startswith("default") for p in parts[1:])
    return json_type(base), optional


def tool_schema(tool: dict[str, Any]) -> dict[str, Any]:
    properties: dict[str, Any] = {}
    required = []
    for name, p in (tool.get("parameters") or {}).items():
        schema, optional = parse_type(str(p.get("type", "str")))
        prop = {**schema, "description": str(p.get("description", ""))}
        properties[name] = prop
        if not optional and p.get("default") in (None, ""):
            required.append(name)
    return {
        "type": "function",
        "function": {
            "name": tool["name"],
            "description": tool.get("description", ""),
            "parameters": {"type": "object", "properties": properties, "required": required},
        },
    }


def convert(record: dict[str, Any]) -> dict[str, Any]:
    """{"id", "messages", "tools"}: the user's query and one assistant message with the calls."""
    tools = [tool_schema(t) for t in json.loads(record["tools"])]
    calls = json.loads(record["answers"])
    return {
        "id": f"xlam-{record['id']}",
        "tools": tools,
        "messages": [
            {"role": "user", "content": record["query"]},
            {
                "role": "assistant",
                "content": "",
                "tool_calls": [
                    {
                        "id": f"call_{i + 1}",
                        "type": "function",
                        "function": {"name": c["name"], "arguments": json.dumps(c["arguments"])},
                    }
                    for i, c in enumerate(calls)
                ],
            },
        ],
    }


def download(token: str | None) -> list[dict[str, Any]]:
    from huggingface_hub import hf_hub_download  # lazy: optional dependency

    path = hf_hub_download(REPO, FILE, repo_type="dataset", revision=REVISION, token=token)
    data: list[dict[str, Any]] = json.loads(Path(path).read_text(encoding="utf-8"))
    return data


def sample(
    records: list[dict[str, Any]], n: int, seed: int
) -> tuple[list[dict[str, Any]], Counter[str]]:
    """Up to `n` converted records in a seeded order, skipping unsupported ones."""
    order = list(range(len(records)))
    random.Random(seed).shuffle(order)
    out: list[dict[str, Any]] = []
    skipped: Counter[str] = Counter()
    for i in order:
        if len(out) == n:
            break
        try:
            out.append(convert(records[i]))
        except UnsupportedTypeError as e:
            skipped[f"unsupported type: {str(e).split('[')[0]}"] += 1
    return out, skipped


def load_token() -> str | None:
    token = os.environ.get("HF_TOKEN")
    env = ROOT / ".env"
    if not token and env.exists():
        for line in env.read_text(encoding="utf-8").splitlines():
            if line.startswith("HF_TOKEN="):
                token = line.split("=", 1)[1].strip().strip("'\"")
    return token


def main(argv: list[str] | None = None) -> int:
    from toolsmith.data.bench import load_cases, load_tasks
    from toolsmith.data.dedup import (
        Text,
        case_texts,
        find_test_overlap,
        hashing_embedder,
        minilm_embedder,
        task_texts,
    )

    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--n", type=int, default=3000, help="records to sample before dedup")
    p.add_argument("--seed", type=int, default=3407)
    p.add_argument("--out", type=Path, default=ROOT / "data/train/xlam_sample.jsonl")
    p.add_argument("--report-dir", type=Path, default=ROOT / "results/phase5/xlam")
    p.add_argument("--ids", type=Path, default=None, help="rebuild exactly these IDs (a JSON list)")
    p.add_argument("--smoke", action="store_true", help="hashing embedder instead of MiniLM")
    args = p.parse_args(argv)

    records = download(load_token())
    if args.ids:
        wanted = json.loads(args.ids.read_text())
        by_id = {f"xlam-{r['id']}": r for r in records}
        rows = [convert(by_id[i]) for i in wanted]
        skipped: Counter[str] = Counter()
        removed: list[str] = []
    else:
        rows, skipped = sample(records, args.n, args.seed)
        bench = ROOT / "data" / "bench"
        test = [t for c in load_cases(bench / "track_a_test.jsonl") for t in case_texts(c)]
        test += [t for k in load_tasks(bench / "track_b_test.jsonl") for t in task_texts(k)]
        train = [Text(r["id"], "user", r["messages"][0]["content"]) for r in rows]
        embed = hashing_embedder() if args.smoke else minilm_embedder()
        removed = sorted({m.train_id for m in find_test_overlap(train, test, embed)})
        rows = [r for r in rows if r["id"] not in removed]

    args.out.parent.mkdir(parents=True, exist_ok=True)
    with args.out.open("w", encoding="utf-8", newline="\n") as f:
        f.writelines(json.dumps(r, ensure_ascii=False) + "\n" for r in rows)
    digest = hashlib.sha256(args.out.read_bytes()).hexdigest()
    print(f"{len(rows)} xLAM rows -> {args.out} (sha256 {digest})")
    if args.ids:
        return 0

    calls = Counter(len(r["messages"][1]["tool_calls"]) for r in rows)
    summary = {
        "dataset": REPO,
        "revision": REVISION,
        "license": "CC BY 4.0",
        "seed": args.seed,
        "sampled": args.n,
        "skipped": dict(skipped),
        "removed_test_overlap": len(removed),
        "removed_ids": removed,
        "kept": len(rows),
        "calls_per_answer": {str(k): v for k, v in sorted(calls.items())},
        "file_sha256": digest,
        "smoke": args.smoke,
    }
    args.report_dir.mkdir(parents=True, exist_ok=True)
    (args.report_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (args.report_dir / "ids.json").write_text(json.dumps([r["id"] for r in rows]) + "\n")
    print(json.dumps({k: v for k, v in summary.items() if k != "removed_ids"}, indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
