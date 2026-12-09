# Compute log

Actual resource use. One row per session (GPU) or per day and model (API). Totals are summed by week. The budget is in `docs/compute_plan.md`. Nothing here is ever paid; the cost column of the report uses published prices as estimates.

## GPU hours

| Date | Platform | Accelerator | Job | Commit | Wall h | GPU h counted by platform | Notes |
|---|---|---|---|---|---|---|---|
| 2026-12-08 | Colab (free) | 1 × T4 | Phase 0 T4 probe, 3 models × (SFT, GRPO, GRPO+vLLM, serve) | 6551225 | ≥ 1.1 | not shown by Colab | 3,922.6 s of timed stages (`results/phase0/t4_probe/summary.md`); installs and downloads not timed, so the session was longer |

Weekly totals:

| Week of | Kaggle h | Colab h | Quota (h) |
|---|---|---|---|
| 2026-12-07 | 0 | ≥ 1.1 | Kaggle: unconfirmed; Colab: unpublished |

## API tokens

| Date | Provider | Model | Job | Requests | Input tokens | Output tokens | Cached tokens |
|---|---|---|---|---|---|---|---|
| 2026-12-09 | Groq (free) | gpt-oss-120b, gpt-oss-20b, qwen3.8-27b | key check, limit headers, 3 Track A dev cases (request size) | 6 | ~7,000 | ~650 | 0 |
| 2026-12-09 | Groq (free) | gpt-oss-120b | Phase 3 baseline, Track A test 80/160 (stopped at the daily cap) | 80 | 190,197 | 15,019 | 0 |
