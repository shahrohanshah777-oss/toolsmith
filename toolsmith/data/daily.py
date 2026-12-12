"""Daily teacher run for the SFT data, with the judge gate (Phase 4; run by the scheduled task).

    python -m toolsmith.data.daily

1. Until the gate has passed for the current skeletons: the teacher rewords the first
   `--gate-examples` skeletons, then the judge scores a seeded sample of `--gate-n` of them
   (`results/phase4/judge_gate/`). The gate is tied to the skeleton file's SHA-256.
2. Gate passed (>= 90%): the teacher continues through all skeletons, resuming each day until the
   daily quota is used up.
3. Gate failed on the judge's raw score: nothing more is generated, and exit code 3 asks for
   every failure to be read. The reading goes in `<gate dir>/adjudication.json`: each failed
   example is a "real" problem or a "judge_error", with a reason. With that file in place, the
   gate passes if at least 90% of the sample passes once judge errors are removed (Rohan's
   decision, docs/decisions.md 2026-12-12: the judge was wrong on 10 of 12 failures in gate 3).
   Real problems still have to be fixed, which changes the skeletons and starts a new gate.

Exit codes: 0 every skeleton is done; 2 stopped at the daily quota (run again tomorrow);
3 the gate failed.
"""

from __future__ import annotations

import argparse
import hashlib
import json
import sys
from pathlib import Path

from toolsmith.data import judge, teacher
from toolsmith.eval.metrics import bootstrap_ci

ROOT = Path(__file__).resolve().parents[2]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _count(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


def confirmed_gate(gate_dir: Path, sha: str) -> dict[str, object] | None:
    """The gate's pass rate once failures read as judge errors are removed, or None if the
    reading is missing, is for other skeletons, or does not cover every failure."""
    path = gate_dir / "adjudication.json"
    reviews_path = gate_dir / "reviews.jsonl"
    if not path.exists() or not reviews_path.exists():
        return None
    adj = json.loads(path.read_text(encoding="utf-8"))
    if adj.get("skeletons_sha256") != sha:
        return None
    lines = reviews_path.read_text(encoding="utf-8").splitlines()
    reviews = [json.loads(line) for line in lines if line.strip()]
    verdicts = adj.get("failures", {})
    failed = [r["id"] for r in reviews if not r["pass"]]
    if any(verdicts.get(i, {}).get("verdict") not in ("real", "judge_error") for i in failed):
        return None
    ok = [0.0 if not r["pass"] and verdicts[r["id"]]["verdict"] == "real" else 1.0 for r in reviews]
    est, lo, hi = bootstrap_ci(ok)
    return {
        "judged": len(reviews),
        "real": sum(1 for i in failed if verdicts[i]["verdict"] == "real"),
        "judge_errors": sum(1 for i in failed if verdicts[i]["verdict"] == "judge_error"),
        "confirmed_pass_rate": {"estimate": est, "ci95_low": lo, "ci95_high": hi},
        "gate_90_percent": est >= 0.9,
    }


def main(argv: list[str] | None = None) -> int:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    p.add_argument("--skeletons", type=Path, default=ROOT / "data/train/skeletons.jsonl")
    p.add_argument("--out", type=Path, default=ROOT / "data/train/sft.jsonl")
    p.add_argument("--usage", type=Path, default=ROOT / "data/train/teacher_usage.jsonl")
    p.add_argument("--gate-dir", type=Path, default=ROOT / "results/phase4/judge_gate")
    p.add_argument("--gate-examples", type=int, default=250)
    p.add_argument("--gate-n", type=int, default=100)
    args = p.parse_args(argv)

    sha = _sha(args.skeletons)
    summary_path = args.gate_dir / "summary.json"
    summary = json.loads(summary_path.read_text()) if summary_path.exists() else None
    if summary and summary.get("skeletons_sha256") != sha:
        summary = None  # the skeletons changed: the old gate does not apply
    teach = ["--in", str(args.skeletons), "--out", str(args.out), "--usage", str(args.usage)]

    if summary is None:
        code = teacher.main([*teach, "--limit", str(max(0, args.gate_examples - _count(args.out)))])
        if code != 0 or _count(args.out) < args.gate_examples:
            return 2
        for stale in ("adjudication.json", "confirmed.json"):  # readings of an older gate
            (args.gate_dir / stale).unlink(missing_ok=True)
        meta = json.dumps({"skeletons_sha256": sha})
        code = judge.main(["--in", str(args.out), "--n", str(args.gate_n),
                           "--out", str(args.gate_dir), "--meta", meta])  # fmt: skip
        if code != 0:
            return 2
        summary = json.loads(summary_path.read_text())
    if not summary["gate_90_percent"]:
        confirmed = confirmed_gate(args.gate_dir, sha)
        if confirmed is None:
            print(f"judge gate failed ({summary['pass_rate']}); read every failure and write "
                  f"{args.gate_dir / 'adjudication.json'}", file=sys.stderr)  # fmt: skip
            return 3
        (args.gate_dir / "confirmed.json").write_text(json.dumps(confirmed, indent=1) + "\n")
        if not confirmed["gate_90_percent"]:
            print(f"judge gate failed after reading: {confirmed}", file=sys.stderr)
            return 3
        print(f"judge gate passed after reading the failures: {confirmed}")
    code = teacher.main(teach)
    if code != 0:
        return code
    return 0 if _count(args.out) >= _count(args.skeletons) else 2


if __name__ == "__main__":
    sys.exit(main())
