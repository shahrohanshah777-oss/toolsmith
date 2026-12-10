"""Daily teacher run for the SFT data, with the judge gate (Phase 4; run by the scheduled task).

    python -m toolsmith.data.daily

1. Until the gate has passed for the current skeletons: the teacher rewords the first
   `--gate-examples` skeletons, then the judge scores a seeded sample of `--gate-n` of them
   (`results/phase4/judge_gate/`). The gate is tied to the skeleton file's SHA-256.
2. Gate passed (>= 90%): the teacher continues through all skeletons, resuming each day until the
   daily quota is used up.
3. Gate failed: nothing more is generated; exit code 3 asks for a human look
   (docs/sft_data_plan.md).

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

ROOT = Path(__file__).resolve().parents[2]


def _sha(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _count(path: Path) -> int:
    if not path.exists():
        return 0
    return sum(1 for line in path.read_text(encoding="utf-8").splitlines() if line.strip())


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
        meta = json.dumps({"skeletons_sha256": sha})
        code = judge.main(["--in", str(args.out), "--n", str(args.gate_n),
                           "--out", str(args.gate_dir), "--meta", meta])  # fmt: skip
        if code != 0:
            return 2
        summary = json.loads(summary_path.read_text())
    if not summary["gate_90_percent"]:
        print(f"judge gate failed ({summary['pass_rate']}); see {args.gate_dir}", file=sys.stderr)
        return 3
    code = teacher.main(teach)
    if code != 0:
        return code
    return 0 if _count(args.out) >= _count(args.skeletons) else 2


if __name__ == "__main__":
    sys.exit(main())
