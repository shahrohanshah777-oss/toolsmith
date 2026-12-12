"""Cost estimates: API tokens x price, self-hosted GPU time x hourly price."""

from __future__ import annotations

import json
from pathlib import Path

import pytest

from toolsmith.report.costs import build, run_cost

PRICING = {
    "checked": "2026-12-10",
    "api": {"m/api": {"provider": "P", "input_per_m": 1.0, "output_per_m": 2.0, "source": "u"}},
    "gpu": {"T4": {"usd_per_hour": 0.36, "instance": "i", "region": "r", "source": "u"}},
    "self_hosted": {"small": "T4"},
}


def test_api_cost_is_tokens_times_price() -> None:
    recs = [{"prompt_tokens": 1_000_000, "completion_tokens": 500_000, "latency_s": 1.0}]
    assert run_cost(recs, "m/api", "big", PRICING) == pytest.approx(1.0 + 1.0)
    no_counts = [{"prompt_tokens": None, "completion_tokens": 3}]
    assert run_cost(no_counts, "m/api", "big", PRICING) is None
    assert run_cost(recs, "unpriced", "big", PRICING) is None


def test_self_hosted_cost_is_gpu_time() -> None:
    recs = [{"latency_s": 1800.0}, {"latency_s": 1800.0}]  # one GPU hour in total
    assert run_cost(recs, "anything", "small", PRICING) == pytest.approx(0.36)


def test_table_per_request_and_per_successful_task(tmp_path: Path) -> None:
    run = tmp_path / "small" / "trackB_test"
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"args": {"model": "x", "trials": 1}}))
    eps = [{"latency_s": 3600.0, "agent_messages": 4, "success": True},
           {"latency_s": 3600.0, "agent_messages": 6, "success": False}]  # fmt: skip
    (run / "results.jsonl").write_text("".join(json.dumps(e) + "\n" for e in eps))
    text = build(tmp_path, PRICING)
    # 2 GPU hours = $0.72 for 10 requests ($72 per 1,000) and 1 success ($0.72 per task).
    assert "| 10 | $0.7200 | $72.00 | 2 | 1 | $0.7200 |" in text


def test_refused_requests_without_token_counts_are_left_out(tmp_path: Path) -> None:
    run = tmp_path / "big" / "trackA_test"
    run.mkdir(parents=True)
    (run / "config.json").write_text(json.dumps({"args": {"model": "m/api"}}))
    recs = [{"prompt_tokens": 1_000_000, "completion_tokens": 0, "latency_s": 1.0},
            {"prompt_tokens": None, "completion_tokens": None, "latency_s": 1.0}]  # fmt: skip
    (run / "results.jsonl").write_text("".join(json.dumps(r) + "\n" for r in recs))
    text = build(tmp_path, PRICING)
    # $1.00 for the one priced request, so $1,000 per 1,000; the refused one is counted apart.
    assert "| 2 (1 unpriced) | $1.00 | $1000.00 |" in text
