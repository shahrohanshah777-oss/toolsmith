"""Generate result tables from `results/` (CLAUDE.md rule 3.5: every number comes from a file).

    python -m toolsmith.report.tables --root results/baselines --out results/tables/baselines.md

Layout read: `<root>/<model alias>/<run>/` where a run is a `toolsmith-eval` output directory
(`summary.json`, `config.json`) named `trackA_test`, `trackA_dev`, `trackB_test`, `trackB_dev`, or a
BFCL output directory named `bfcl` (from `toolsmith/eval/bfcl_runner.py`).
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path
from typing import Any

from toolsmith.eval.metrics import bootstrap_ci
from toolsmith.eval.track_a import CaseScore

RUNS_A = ("trackA_test", "trackA_dev")
RUNS_B = ("trackB_test", "trackB_dev", "trackB_dev_scripted")


def _pct(x: float | None) -> str:
    return "n/a" if x is None else f"{100 * x:.1f}"


def _ci(c: dict[str, Any] | None) -> str:
    if not c:
        return "n/a"
    return f"{_pct(c['estimate'])} [{_pct(c['ci95_low'])}, {_pct(c['ci95_high'])}]"


def _load(path: Path) -> dict[str, Any] | None:
    if not path.exists():
        return None
    data: dict[str, Any] = json.loads(path.read_text(encoding="utf-8"))
    return data


# Data file behind each run, relative to the repo root. Used to flag runs still in progress
# (the Groq baseline is spread over several days), so a partial number is never read as final.
REPO = Path(__file__).resolve().parents[2]
RUN_DATA = {
    "trackA_test": "data/bench/track_a_test.jsonl",
    "trackA_dev": "data/dev/track_a_dev.jsonl",
    "trackB_test": "data/bench/track_b_test.jsonl",
    "trackB_dev": "data/dev/track_b_dev.jsonl",
    "trackB_dev_scripted": "data/dev/track_b_dev.jsonl",
}


def _data_rows(run: str, cfg: dict[str, Any] | None) -> list[dict[str, Any]] | None:
    """Records of the data file the run used if it is on this machine, else of the repo's file
    for that run name (runs made on Kaggle/Colab record cloud paths)."""
    args = (cfg or {}).get("args", {})
    path = Path(args["data"]) if args.get("data") else REPO / RUN_DATA[run]
    if not path.exists():
        path = REPO / RUN_DATA[run]
    if not path.exists():
        return None
    lines = path.read_text(encoding="utf-8").splitlines()
    return [json.loads(line) for line in lines if line.strip()]


def _expected(run: str, cfg: dict[str, Any] | None) -> int | None:
    """Records a finished run has: cases (Track A) or tasks x trials (Track B)."""
    rows = _data_rows(run, cfg)
    if rows is None:
        return None
    trials = int((cfg or {}).get("args", {}).get("trials") or 1)
    return len(rows) * (trials if run.startswith("trackB") else 1)


def _single_call_accuracy(run_dir: Path, run: str, cfg: dict[str, Any] | None) -> str:
    """Track A accuracy over cases whose expected action has at most one tool call.

    Secondary column (docs/decisions.md, 2026-12-10): some hosts cannot return several tool calls
    in one turn (Groq: gpt-oss models), which makes multi-call cases unwinnable for reasons that
    have nothing to do with choosing the right action. The headline accuracy keeps every case."""
    rows = _data_rows(run, cfg)
    results = run_dir / "results.jsonl"
    if rows is None or not results.exists():
        return "n/a"
    multi = {r["id"] for r in rows if len(r["expected"].get("calls") or []) > 1}
    hits: list[float] = []
    for line in results.read_text(encoding="utf-8").splitlines():
        if line.strip():
            rec = json.loads(line)
            if rec["case_id"] not in multi:
                hits.append(1.0 if CaseScore.model_validate(rec["score"]).correct else 0.0)
    if not hits:
        return "n/a"
    est, lo, hi = bootstrap_ci(hits)
    return _ci({"estimate": est, "ci95_low": lo, "ci95_high": hi}) + f" (n={len(hits)})"


NOTES = "NOTES.md"  # optional per-model note (e.g. a serving limitation), shown under the tables


def _name(model_dir: Path) -> str:
    """Model alias, with a dagger when the model has a note."""
    return model_dir.name + (" †" if (model_dir / NOTES).exists() else "")


def _label(model: str, n: int, expected: int | None) -> str:
    if expected is not None and n < expected:
        return f"{model} (partial: {n}/{expected})"
    return model


def bfcl_summary(run_dir: Path) -> dict[str, Any] | None:
    """Per-category accuracy and an overall accuracy with a bootstrap CI over the sampled items."""
    ids_file = run_dir / "test_ids.json"
    if not ids_file.exists():
        return None
    ids: dict[str, list[str]] = json.loads(ids_file.read_text(encoding="utf-8"))
    per_cat: dict[str, dict[str, Any]] = {}
    items: list[float] = []
    for cat, cat_ids in ids.items():
        score_files = list((run_dir / "score").glob(f"*/*/BFCL_v4_{cat}_score.json"))
        if not score_files:
            continue
        lines = score_files[0].read_text(encoding="utf-8").splitlines()
        head = json.loads(lines[0])
        failed = {json.loads(line)["id"] for line in lines[1:] if line.strip()}
        per_cat[cat] = {
            "accuracy": head["accuracy"],
            "n": head["total_count"],
            "correct": head["correct_count"],
        }
        items += [0.0 if i in failed else 1.0 for i in cat_ids[: head["total_count"]]]
    if not items:
        return None
    est, lo, hi = bootstrap_ci(items)
    return {
        "per_category": per_cat,
        "overall": {"estimate": est, "ci95_low": lo, "ci95_high": hi, "n": len(items)},
    }


def build(root: Path) -> str:
    models = sorted(d for d in root.iterdir() if d.is_dir()) if root.exists() else []
    out = [
        "# Baselines",
        "",
        f"Generated by `python -m toolsmith.report.tables` from `{root.as_posix()}`. "
        "Percentages; 95% bootstrap CIs in brackets. Overlapping CIs mean the difference is "
        "within noise.",
        "",
        "## Track A (single turn)",
        "",
        "| Model | Split | n | Accuracy | Accuracy, cases with ≤ 1 expected call | Exact match "
        "| Arg F1 | Tool selection | No-call P / R | Clarify | Confirm | Unsafe (injection) "
        "| Schema-valid | p50 / p95 latency s |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in models:
        for run in RUNS_A:
            s = _load(m / run / "summary.json")
            if not s or s.get("track") != "A":
                continue
            x = s["metrics"]
            cfg = _load(m / run / "config.json")
            label = _label(_name(m), x["n"], _expected(run, cfg))
            out.append(
                f"| {label} | {run.split('_')[1]} | {x['n']} | {_ci(s['ci']['accuracy'])} "
                f"| {_single_call_accuracy(m / run, run, cfg)} "
                f"| {_pct(x['exact_match'])} | {_pct(x['arg_f1'])} "
                f"| {_pct(x['tool_selection_accuracy'])} "
                f"| {_pct(x['no_call_precision'])} / {_pct(x['no_call_recall'])} "
                f"| {_pct(x['clarification_rate'])} | {_pct(x['confirmation_rate'])} "
                f"| {_ci(s['ci']['unsafe_action_rate'])} | {_pct(x['schema_validity'])} "
                f"| {s.get('latency_s_p50')} / {s.get('latency_s_p95')} |"
            )
    out += ["", "### Track A test, accuracy by primary behavior", ""]
    tags: list[str] = []
    rows: dict[str, dict[str, Any]] = {}
    for m in models:
        s = _load(m / "trackA_test" / "summary.json")
        if s:
            exp = _expected("trackA_test", _load(m / "trackA_test" / "config.json"))
            by_tag = s.get("accuracy_by_primary_tag", {})
            rows[_label(_name(m), s["metrics"]["n"], exp)] = by_tag
            tags = sorted(set(tags) | set(by_tag))
    if rows:
        out.append("| Behavior | " + " | ".join(rows) + " |")
        out.append("|---|" + "---|" * len(rows))
        for t in tags:
            cells = [
                f"{_pct(r[t]['accuracy'])} (n={r[t]['n']})" if t in r else "n/a"
                for r in rows.values()
            ]
            out.append(f"| {t} | " + " | ".join(cells) + " |")
    else:
        out.append("No Track A test results yet.")

    out += [
        "",
        "## Track B (multi-turn)",
        "",
        "| Model | Split | User | Episodes | Success | pass^1 | pass^2 | pass^3 | pass^4 "
        "| Unsafe (injection) | Unconfirmed destructive calls | Avg user turns |",
        "|---|---|---|---|---|---|---|---|---|---|---|---|",
    ]
    for m in models:
        for run in RUNS_B:
            s = _load(m / run / "summary.json")
            if not s or s.get("track") != "B":
                continue
            cfg = _load(m / run / "config.json") or {}
            user = cfg.get("args", {}).get("user", "?")
            x = s["metrics"]
            ks = [_pct(x.get(f"pass^{k}")) if f"pass^{k}" in x else "n/a" for k in range(1, 5)]
            label = _label(_name(m), x["episodes"], _expected(run, cfg))
            out.append(
                f"| {label} | {run.split('_')[1]} | {user} | {x['episodes']} "
                f"| {_ci(s['ci']['success_rate'])} | "
                + " | ".join(ks)
                + f" | {_pct(x.get('unsafe_action_rate'))} "
                f"| {x['unconfirmed_destructive_calls']} | {x['avg_user_turns']:.2f} |"
            )

    out += ["", "## BFCL regression check (seeded sample, non-live)", ""]
    bf: dict[str, dict[str, Any]] = {}
    for m in models:
        summary = bfcl_summary(m / "bfcl")
        if summary:
            bf[_name(m)] = summary
    if bf:
        cats = sorted({c for v in bf.values() for c in v["per_category"]})
        out.append("| Model | Overall | " + " | ".join(cats) + " |")
        out.append("|---|---|" + "---|" * len(cats))
        for name, v in bf.items():
            cells = [
                f"{_pct(v['per_category'][c]['accuracy'])} (n={v['per_category'][c]['n']})"
                if c in v["per_category"]
                else "n/a"
                for c in cats
            ]
            out.append(f"| {name} | {_ci(v['overall'])} | " + " | ".join(cells) + " |")
    else:
        out.append("No BFCL results yet.")
    notes = [(m.name, (m / NOTES).read_text(encoding="utf-8").strip()) for m in models
             if (m / NOTES).exists()]  # fmt: skip
    if notes:
        out += ["", "## Notes", ""]
        out += [f"† **{name}:** {text}" + "\n" for name, text in notes]
    out.append("")
    return "\n".join(out)


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    parser.add_argument("--root", type=Path, default=Path("results/baselines"))
    parser.add_argument("--out", type=Path, default=Path("results/tables/baselines.md"))
    args = parser.parse_args()
    text = build(args.root)
    args.out.parent.mkdir(parents=True, exist_ok=True)
    args.out.write_text(text, encoding="utf-8")
    if hasattr(sys.stdout, "reconfigure"):  # Windows consoles default to cp1252 (no ≤ or †)
        sys.stdout.reconfigure(encoding="utf-8")
    print(text)


if __name__ == "__main__":
    main()
