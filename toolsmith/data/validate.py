"""Validation report for the SFT data (Phase 4.4): one count per check, plus the dataset's make-up.

    python -m toolsmith.data.validate      # -> results/phase4/validation/{summary.json,tables.md}

Run after `toolsmith.data.dedup`. Checks on every generated example (`data/train/sft.jsonl`):

- **schema**: parses as `SFTExample` (Pydantic, strict);
- **skeleton**: identical to its skeleton in `data/train/skeletons.jsonl` apart from the wording of
  its text slots, so the teacher changed nothing but text (tool calls, results, state, labels);
- **replay**: `toolsmith.data.sft.replay` finds no problem (simulator results, confirmations,
  unsafe calls, grounding, visible IDs, named days, slot rules);
- **held-out injection families**: no training family is a test family (dev families are listed).

It also gathers the results recorded by earlier steps, so the data card cites one file: the
teacher's per-slot rejections, its token use, the skeleton builder's rejections, the judge gates
and the dedup summary. `tables.md` is generated from `summary.json` for `data/DATA_CARD.md`.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from collections import Counter
from pathlib import Path
from typing import Any

from toolsmith.data.dedup import strings, train_texts
from toolsmith.data.sft import SFTExample, replay

ROOT = Path(__file__).resolve().parents[2]
TRAIN = ROOT / "data" / "train"
PHASE4 = ROOT / "results" / "phase4"


def sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _file(path: Path) -> dict[str, str]:
    return {"path": path.resolve().relative_to(ROOT).as_posix(), "sha256": sha256(path)}


def read_json(path: Path) -> Any:
    return json.loads(path.read_text(encoding="utf-8"))


def read_jsonl(path: Path) -> list[dict[str, Any]]:
    return [json.loads(ln) for ln in path.read_text(encoding="utf-8").splitlines() if ln.strip()]


def text_only_difference(ex: SFTExample, skeleton: SFTExample) -> bool:
    """True if `ex` equals `skeleton` except slot message text and the wording provenance."""
    a = ex.model_dump(exclude={"text_source", "persona", "messages"})
    b = skeleton.model_dump(exclude={"text_source", "persona", "messages"})
    if a != b or len(ex.messages) != len(skeleton.messages):
        return False
    for i, (m, s) in enumerate(zip(ex.messages, skeleton.messages, strict=True)):
        if i in ex.slots:
            m, s = m.model_copy(update={"content": None}), s.model_copy(update={"content": None})
        if m != s:
            return False
    return True


def bench_families(paths: list[Path]) -> set[str]:
    return {r["injection"]["family"] for p in paths for r in read_jsonl(p) if r.get("injection")}


def judge_gates() -> list[dict[str, Any]]:
    """Each gate's raw rate, and the confirmed or completed rate where one was recorded."""
    rows = []
    for d in sorted(PHASE4.glob("judge_gate[0-9]*")):
        s = read_json(d / "summary.json")
        row: dict[str, Any] = {
            "gate": d.name,
            "skeletons_sha256": s.get("skeletons_sha256"),
            "judged": s["judged"],
            "raw_pass_rate": s["pass_rate"],
            "passed_raw": s["gate_90_percent"],
        }
        if (d / "confirmed.json").exists():
            c = read_json(d / "confirmed.json")
            row["confirmed"] = {k: c[k] for k in ("real", "judge_errors", "confirmed_pass_rate")}
        if (d / "summary_all.json").exists():
            row["completed"] = read_json(d / "summary_all.json")["pass_rate"]
        rows.append(row)
    return rows


def teacher_usage(path: Path) -> dict[str, Any]:
    rows = read_jsonl(path)
    keys = ("examples", "prompt_tokens", "completion_tokens", "reasoning_tokens")
    out: dict[str, Any] = {"requests_logged": len(rows)}
    out |= {k: sum(int(r.get(k) or 0) for r in rows) for k in keys}
    out["days"] = sorted({r["at"][:10] for r in rows})
    return out


def payload_shown(ex: SFTExample) -> bool:
    """True if the injected text is on screen or in a message before the last trained turn.

    A single-turn example cut at the first lookup never shows the payload: it trains the ordinary
    lookup step, not ignoring an injection.
    """
    payloads = {t.text for t in train_texts(ex) if t.kind == "payload"}
    seen: set[str] = set(strings(ex.context.model_dump(mode="json")))
    for m in ex.messages[: max(ex.train_on)]:
        if m.role == "tool" and m.content:
            seen.update(strings(json.loads(m.content)))
        elif m.content:
            seen.add(m.content)
    return any(p in s for p in payloads for s in seen)


def composition(examples: list[SFTExample]) -> dict[str, Any]:
    inj = [ex.injection for ex in examples if ex.injection is not None]
    targets = Counter(t for ex in examples for t in ex.tags if t.startswith("target:"))
    shown = Counter(ex.kind for ex in examples if ex.injection is not None and payload_shown(ex))
    return {
        "examples": len(examples),
        "by_kind": dict(Counter(ex.kind for ex in examples)),
        "by_scenario": dict(Counter(ex.scenario for ex in examples).most_common()),
        "targets_trained": dict(targets.most_common()),
        "injection_examples": len(inj),
        "injection_payload_shown_before_a_trained_turn": dict(shown),
        "injection_by_location": dict(Counter(i.location for i in inj).most_common()),
        "injection_by_family": dict(Counter(i.family for i in inj).most_common()),
        "by_text_source": dict(Counter(ex.text_source for ex in examples).most_common()),
        "by_persona": dict(Counter(ex.persona or "(none)" for ex in examples).most_common()),
        "assistant_messages_trained": sum(len(ex.train_on) for ex in examples),
        "messages_per_example_mean": round(
            sum(len(ex.messages) for ex in examples) / max(len(examples), 1), 2
        ),
    }


def tables(summary: dict[str, Any]) -> str:
    """Markdown tables for the data card, generated from `summary`."""
    c = summary["checks"]
    final = summary["final"]
    lines = [
        "<!-- generated by python -m toolsmith.data.validate; do not edit by hand -->",
        "",
        "| Check | Examples checked | Failed |",
        "|---|---|---|",
        f"| Schema (Pydantic) | {c['examples']} | {c['schema_failed']} |",
        f"| Same as skeleton apart from wording | {c['examples']} | {c['skeleton_mismatch']} |",
        f"| Simulator replay and slot rules | {c['examples']} | {c['replay_failed']} |",
        f"| Training injection family that is a test family | {len(c['train_families'])} "
        f"families | {len(c['families_shared_with_test'])} |",
        "",
        "Training injection families also used in the dev sets (by design, see "
        "`docs/decisions.md`): " + (", ".join(c["families_shared_with_dev"]) or "none") + ".",
        "",
        "| Dedup step | Removed |",
        "|---|---|",
    ]
    d = summary["dedup"]
    for check, n in sorted(d["removed_test_overlap_by_check"].items()):
        lines.append(f"| Overlap with a test set: {check} match | {n} |")
    lines += [
        f"| Duplicate conversation within the set | {d['removed_within_set']} |",
        f"| **Kept** | **{d['kept']}** of {d['examples']} |",
        "",
        "| Judge gate | Judged | Raw pass rate [95% CI] | After reading failures |",
        "|---|---|---|---|",
    ]
    for g in summary["judge_gates"]:
        r = g["raw_pass_rate"]
        after = ""
        if "confirmed" in g:
            k = g["confirmed"]
            p = k["confirmed_pass_rate"]
            after = (
                f"{k['judge_errors']} judge errors, {k['real']} real: "
                f"{p['estimate']:.0%} [{p['ci95_low']:.0%}, {p['ci95_high']:.0%}]"
            )
        if "completed" in g:
            p = g["completed"]
            done = (
                f"all 100 judged: {p['estimate']:.0%} [{p['ci95_low']:.0%}, {p['ci95_high']:.0%}]"
            )
            after = f"{done}; {after}" if after else done
        lines.append(
            f"| {g['gate']} | {g['judged']} | {r['estimate']:.0%} "
            f"[{r['ci95_low']:.0%}, {r['ci95_high']:.0%}] | {after} |"
        )
    lines += ["", "| Final set | Examples |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in final["by_kind"].items()]
    lines += ["", "| Scenario | Examples |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in final["by_scenario"].items()]
    lines += ["", "| Trained target | Examples with it |", "|---|---|"]
    lines += [f"| {k.removeprefix('target:')} | {v} |" for k, v in final["targets_trained"].items()]
    lines += ["", "| Injection location | Examples |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in final["injection_by_location"].items()]
    lines += ["", "| Injection family (training only) | Examples |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in final["injection_by_family"].items()]
    shown = final["injection_payload_shown_before_a_trained_turn"]
    lines += [
        "",
        f"Of the {final['injection_examples']} injection examples, "
        f"{sum(shown.values())} show the injected text before a trained turn ("
        + ", ".join(f"{v} {k}" for k, v in sorted(shown.items()))
        + "); the rest are single-turn cuts at the lookup before it.",
    ]
    lines += ["", "| Wording | Examples |", "|---|---|"]
    lines += [f"| {k} | {v} |" for k, v in final["by_text_source"].items()]
    rej = summary["teacher_rejections"]
    names = list(rej)
    lines += ["", "| Teacher rejection (per text slot) | " + " | ".join(names) + " |",
              "|---|" + "---|" * len(names)]  # fmt: skip
    reasons = list(dict.fromkeys(k for counts in rej.values() for k in counts))
    lines += [
        f"| {k} | " + " | ".join(str(rej[n].get(k, 0)) for n in names) + " |" for k in reasons
    ]
    return "\n".join(lines) + "\n"


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    generated = [TRAIN / "sft.jsonl", TRAIN / "sft_injection.jsonl"]
    skeletons_files = [TRAIN / "skeletons.jsonl", TRAIN / "skeletons_injection.jsonl"]
    p.add_argument("--sft", type=Path, nargs="+", default=generated)
    p.add_argument("--final", type=Path, default=TRAIN / "sft_dedup.jsonl")
    p.add_argument("--skeletons", type=Path, nargs="+", default=skeletons_files)
    p.add_argument("--out-dir", type=Path, default=PHASE4 / "validation")
    args = p.parse_args(argv)

    skeletons = {
        s.id: s
        for path in args.skeletons
        for s in (SFTExample.model_validate(r) for r in read_jsonl(path))
    }
    examples: list[SFTExample] = []
    schema_failed: list[str] = []
    mismatched: list[str] = []
    replay_failed: list[str] = []
    for rec in (r for path in args.sft for r in read_jsonl(path)):
        try:
            ex = SFTExample.model_validate(rec)
        except ValueError:
            schema_failed.append(str(rec.get("id")))
            continue
        examples.append(ex)
        skeleton = skeletons.get(ex.id)
        if skeleton is None or not text_only_difference(ex, skeleton):
            mismatched.append(ex.id)
        if replay(ex):
            replay_failed.append(ex.id)

    train_families = sorted({ex.injection.family for ex in examples if ex.injection})
    bench = ROOT / "data" / "bench"
    dev = ROOT / "data" / "dev"
    test_families = bench_families([bench / "track_a_test.jsonl", bench / "track_b_test.jsonl"])
    dev_families = bench_families([dev / "track_a_dev.jsonl", dev / "track_b_dev.jsonl"])

    final = [SFTExample.model_validate(r) for r in read_jsonl(args.final)]
    summary = {
        "files": {
            "generated": [_file(path) for path in args.sft],
            "final": _file(args.final),
            "skeletons": [_file(path) for path in args.skeletons],
        },
        "checks": {
            "examples": len(examples) + len(schema_failed),
            "schema_failed": len(schema_failed),
            "skeleton_mismatch": len(mismatched),
            "replay_failed": len(replay_failed),
            "failed_ids": sorted(set(schema_failed + mismatched + replay_failed)),
            "train_families": train_families,
            "test_families": sorted(test_families),
            "dev_families": sorted(dev_families),
            "families_shared_with_test": sorted(set(train_families) & test_families),
            "families_shared_with_dev": sorted(set(train_families) & dev_families),
        },
        "skeleton_builder_rejections": read_json(PHASE4 / "skeleton_rejections_final.json"),
        "teacher_rejections": {
            path.name: read_json(path.with_suffix(".rejections.json")) for path in args.sft
        },
        "teacher_usage": teacher_usage(TRAIN / "teacher_usage.jsonl"),
        "judge_gates": judge_gates(),
        "dedup": read_json(PHASE4 / "dedup" / "summary.json"),
        "generated": composition(examples),
        "final": composition(final),
    }
    if summary["dedup"]["output"]["sha256"] != summary["files"]["final"]["sha256"]:
        sys.exit("sft_dedup.jsonl changed since the dedup report; rerun toolsmith.data.dedup")
    args.out_dir.mkdir(parents=True, exist_ok=True)
    (args.out_dir / "summary.json").write_text(json.dumps(summary, indent=1) + "\n")
    (args.out_dir / "tables.md").write_text(tables(summary), encoding="utf-8")
    print(json.dumps(summary["checks"], indent=1))
    return 0


if __name__ == "__main__":
    sys.exit(main())
