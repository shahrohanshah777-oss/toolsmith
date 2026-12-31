# Compute log

Actual resource use. One row per session (GPU) or per day and model (API). Totals are summed by week. The budget is in `docs/compute_plan.md`. Nothing here is ever paid; the cost column of the report uses published prices as estimates.

## GPU hours

| Date | Platform | Accelerator | Job | Commit | Wall h | GPU h counted by platform | Notes |
|---|---|---|---|---|---|---|---|
| 2026-12-08 | Colab (free) | 1 × T4 | Phase 0 T4 probe, 3 models × (SFT, GRPO, GRPO+vLLM, serve) | 6551225 | ≥ 1.1 | not shown by Colab | 3,922.6 s of timed stages (`results/phase0/t4_probe/summary.md`); installs and downloads not timed, so the session was longer |
| 2026-12-09 | Kaggle | 2 × T4 (agent GPU 0, simulated user GPU 1) | Phase 3 base-model baseline (Qwen3.5-2B, vLLM 0.34.0): Track A test + dev, Track B test (4 trials) + dev (LLM and scripted user), BFCL sample | 1d05121 | ≥ 1.95 | see Kaggle quota page | 7,027.1 s of timed stages incl. 120.0 s server start (`results/baselines/qwen3.5-2b-base/stages.json`). Interactive session, which also covered the failed starts while fixing FlashInfer's `-lcuda` link, so the session was longer |
| 2026-12-22 | Kaggle | 1 × T4 (of 2) | Phase 5 SFT speed trial: `sft_main`, 20 steps (`results/runs/sft-main-trial20/`) | a6fc456 | ≥ 0.21 | see Kaggle quota page | 761.2 s in the training process (516.4 s training); installs and cloning not timed, so the session was longer |
| 2026-12-22 | Kaggle | 2 × T4 (vLLM on GPU 0) | Phase 5 dev-eval pipeline check: base model Track A dev (rebuilt set), trial adapter Track A dev (`results/phase5/eval_logs/2026-12-22_pipeline_check/`) | c5cda30 | ≥ 0.27 | see Kaggle quota page | 958.0 s of timed stages (302.1 + 655.9); installs and server starts not timed, so the session was longer |

Weekly totals:

| Week of | Kaggle h | Colab h | Quota (h) |
|---|---|---|---|
| 2026-12-07 | ≥ 1.95 | ≥ 1.1 | Kaggle: 30 GPU h/week (confirmed); Colab: unpublished |
| 2026-12-21 | ≥ 0.48 | 0 | same |

## API tokens

| Date | Provider | Model | Job | Requests | Input tokens | Output tokens | Cached tokens |
|---|---|---|---|---|---|---|---|
| 2026-12-09 | Groq (free) | gpt-oss-120b, gpt-oss-20b, qwen3.8-27b | key check, limit headers, 3 Track A dev cases (request size) | 6 | ~7,000 | ~650 | 0 |
| 2026-12-09 | Groq (free) | gpt-oss-120b | Phase 3 baseline, Track A test 80/160 (stopped at the daily cap) | 80 | 190,197 | 15,019 | 0 |
| 2026-12-10 | Groq (free) | qwen3.8-27b | limit headers + parallel-call check; BFCL `--extra-body` check (2 items) | 3 | 1,059 | 180 | 0 |
| 2026-12-10 | Groq (free) | gpt-oss-20b | Phase 4 teacher probe: JSON-mode check + three probe runs (260 examples; the two measured runs are in `results/phase4/teacher_probe/`) | 24 | 42,580 | 25,914 | 0 |
| 2026-12-10 | Groq (free) | gpt-oss-20b | Phase 4 content pools (`data/train/pools.json` meta: 32 + 8 requests) | 40 | 9,426 | 14,498 | 0 |
| 2026-12-10 | Groq (free) | gpt-oss-20b | Phase 4 teacher, first 250 examples, and judge gate 1 on 100 (failed; `results/phase4/judge_gate1/`) | 38 | 54,232 | 27,933 | 0 |
| 2026-12-10 | Groq (free) | gpt-oss-120b | Phase 3 baseline, Track A test 78 more cases (`api_usage.jsonl`); then BFCL 129/250 items until the 4-hour cap (BFCL does not report tokens) | 78 + BFCL | 189,859 + BFCL | 10,145 + BFCL | 0 |
| 2026-12-10 | Groq (free) | qwen3.8-27b | Phase 3 baseline, Track A test 23 cases, then stopped on connection errors (PC likely asleep) | 23 | 111,667 | 1,412 | 0 |
| 2026-12-11 | Groq (free) | gpt-oss-20b | Phase 4 judge gate 2 on 100 (passed, 92%; `results/phase4/judge_gate2/`) | 20 | 35,915 | 9,476 | 0 |
| 2026-12-11 | Groq (free) | gpt-oss-20b | Phase 4 teacher, 790 examples (`data/train/teacher_usage.jsonl`) | 53 | 101,683 | 64,300 | 0 |
| 2026-12-11 | Groq (free) | gpt-oss-20b | two checks of Groq's tool-call rejection (error body; invalid call in history) | 2 | ~200 | ~250 | 0 |
| 2026-12-11 | Groq (free) | gpt-oss-120b | Phase 3 baseline: Track A test, 2 cases rerun (both refused by Groq, so no usage reported); BFCL, the remaining 121 of 250 items (BFCL does not report tokens) | 2 + BFCL | 0 + BFCL | 0 + BFCL | 0 |
| 2026-12-11 | Groq (free) | qwen3.8-27b | Phase 3 baseline: Track A test, 1 case scored (refused by Groq, no usage); 4 requests refused by the per-minute limit | 5 | 0 | 0 | 0 |
| 2026-12-12 | Groq (free) | qwen3.8-27b | two test requests to check the per-minute limit (`max_tokens` 16 and 1,024) | 2 | 30 | 21 | 0 |
| 2026-12-12 | Groq (free) | gpt-oss-20b | Phase 4 judge gate 3 on 100 (failed, 88%; `results/phase4/judge_gate3/`) | 20 | 36,705 | 9,334 | 0 |
| 2026-12-12 | Groq (free) | gpt-oss-120b | Phase 3 baseline, Track A dev 87/200 cases until the daily cap (`api_usage.jsonl`) | 87 | 204,849 | 13,186 | 0 |
| 2026-12-12 | Groq (free) | qwen3.8-27b | Phase 3 baseline, Track A test 40 more cases (10 refused by Groq, no usage); 2 per-minute retries | 40 | 148,768 | 3,280 | 0 |
| 2026-12-13 | Groq (free) | gpt-oss-20b | Phase 4 judge gate 4: crashed on a DNS failure after the PC woke from sleep, before writing any result (usage not recorded) | unknown, at most 20 | unknown | unknown | 0 |
| 2026-12-13 | Groq (free) | gpt-oss-120b | Phase 3 baseline, Track B test 1 episode (`trackB_test/results.jsonl`); the task then stopped, so `api_usage.jsonl` has no row | 6 | 17,248 | 940 | 0 |
| 2026-12-14 | Groq (free) | gpt-oss-20b | Phase 4 judge gate 4 on 100 (failed, 88%; 97% after reading; `results/phase4/judge_gate4/`) | 20 | 36,155 | 10,183 | 0 |
| 2026-12-14 | Groq (free) | gpt-oss-120b | Phase 3 baseline, Track B test 15 more episodes until the daily cap (`api_usage.jsonl`). The reported tokens exceed the 200K daily limit; not yet explained (possibly prompt caching) | 85 | 242,311 | 18,148 | 0 |
| 2026-12-14 | Groq (free) | qwen3.8-27b | Phase 3 baseline, Track A test 40 more cases until the daily cap (`api_usage.jsonl`) | 40 | 164,757 | 2,148 | 0 |
| 2026-12-15 | Groq (free) | gpt-oss-20b | Phase 4 judge gate 5 (passed; 84 of 100 judged in the run; `results/phase4/judge_gate5/`) | 20 | 46,313 | 8,328 | 0 |
| 2026-12-15 | Groq (free) | gpt-oss-20b | Phase 4 teacher, 749 examples (`data/train/teacher_usage.jsonl`) | 49 | 103,458 | 51,239 | 0 |
| 2026-12-15 | Groq (free) | gpt-oss-20b | judging the 16 examples gate 5 left out (`judge_gate5/summary_all.json`) | 4 | 8,181 | 1,627 | 0 |
| 2026-12-15 | Groq (free) | all three | one request per model to read the new rate-limit headers (`docs/free_tier_limits.md`) | 3 | ~30 | 3 | 0 |
| 2026-12-15 | Groq (free) | gpt-oss-120b | Phase 3 baseline, Track B test 7 more episodes until the new 100-requests/day limit (`api_usage.jsonl`) | 36 | 93,596 | 5,848 | 0 |
| 2026-12-15 | Groq (free) | qwen3.8-27b | Phase 3 baseline, Track A test 40 more cases until the daily cap (`api_usage.jsonl`) | 40 | 200,159 | 2,018 | 0 |
| 2026-12-16 | Groq (free) | gpt-oss-20b | Phase 4 teacher, 934 examples, until the daily token cap (`data/train/teacher_usage.jsonl`) | 63 | 129,747 | 68,225 | 0 |
| 2026-12-16 | Groq (free) | gpt-oss-120b | Phase 3 baseline, Track B test 10 more episodes until the daily request cap (`api_usage.jsonl`; requests = agent messages in `trackB_test/results.jsonl`) | 60 | 159,650 | 9,178 | 0 |
| 2026-12-16 | Groq (free) | qwen3.8-27b | Phase 3 baseline: Track A test, the last 16 cases (`api_usage.jsonl`); then BFCL until the request cap, continuing slowly into the night (BFCL does not report tokens) | 16 + BFCL | 64,250 + BFCL | 543 + BFCL | 0 |
| 2026-12-17 | Groq (free) | gpt-oss-20b | Phase 4 teacher, 990 examples, until the daily token cap (`data/train/teacher_usage.jsonl`) | 67 | 138,988 | 69,710 | 0 |
| 2026-12-17 | Groq (free) | gpt-oss-120b | Phase 3 baseline, Track B test 8 more episodes until the daily request cap (`api_usage.jsonl`) | 30 | 75,725 | 5,697 | 0 |
| 2026-12-17 | Groq (free) | qwen3.8-27b | Phase 3 baseline, BFCL (194 of 250 items saved by the end of the 4-hour cap; 3 connection-error items from the night before redone; BFCL does not report tokens) | BFCL | BFCL | BFCL | 0 |
| 2026-12-18 | Groq (free) | gpt-oss-20b | Phase 4 teacher, 1,041 examples, until the daily token cap (`data/train/teacher_usage.jsonl`) | 69 | 142,541 | 71,399 | 0 |
| 2026-12-18 | Groq (free) | gpt-oss-120b | Phase 3 baseline, Track B test 13 more episodes until the daily request cap (`api_usage.jsonl`) | 55 | 137,599 | 7,397 | 0 |
| 2026-12-18 | Groq (free) | qwen3.8-27b | Phase 3 baseline: BFCL, the last 56 items (BFCL does not report tokens); then Track B test, 5 episodes until the daily request cap (`api_usage.jsonl`) | BFCL + 29 | BFCL + 144,657 | BFCL + 1,966 | 0 |
| 2026-12-19 | Groq (free) | gpt-oss-20b | Phase 4 teacher, the last 551 examples; 5,000 of 5,000 done (`data/train/teacher_usage.jsonl`) | 40 | 78,686 | 44,115 | 0 |
| 2026-12-19 | Groq (free) | gpt-oss-120b | Phase 3 baseline, Track B test 17 more episodes until the daily request cap (`api_usage.jsonl`). Reported tokens again exceed the 200K daily limit; not explained | 87 | 234,991 | 14,984 | 0 |
| 2026-12-19 | Groq (free) | qwen3.8-27b | Phase 3 baseline, Track B test 6 more episodes until the daily request cap (`api_usage.jsonl`) | 29 | 144,331 | 1,960 | 0 |
| 2026-12-20 | Groq (free) | gpt-oss-120b | Phase 3 baseline, Track B test 23 more episodes until the daily request cap (`api_usage.jsonl`). Reported tokens exceed the 200K daily limit; not explained | 92 | 242,791 | 10,395 | 0 |
| 2026-12-20 | Groq (free) | qwen3.8-27b | Phase 3 baseline, Track B test 15 more episodes until the daily request cap (`api_usage.jsonl`). Reported tokens exceed the 200K daily limit; not explained | 61 | 307,629 | 4,200 | 0 |
| 2026-12-21 | Groq (free) | gpt-oss-20b | Phase 4 teacher, 300 extra injection examples (`data/train/teacher_usage.jsonl`) | 21 | 58,773 | 20,633 | 0 |
| 2026-12-21 | Groq (free) | gpt-oss-20b | Phase 4 judge gate 6 on the extra examples (passed, 88 of 100 judged; `results/phase4/judge_gate6/summary.json`) | 32 | 87,603 | 7,461 | 0 |
| 2026-12-21 | Groq (free) | gpt-oss-20b | judging the 12 examples gate 6 left out (`judge_gate6/summary_all.json`) | 3 | 7,547 | 1,132 | 0 |
| 2026-12-21 | Groq (free) | gpt-oss-120b | Phase 3 baseline, Track B test 9 more episodes until the daily request cap (`api_usage.jsonl`) | 38 | 114,009 | 4,621 | 0 |
| 2026-12-21 | Groq (free) | qwen3.8-27b | Phase 3 baseline, Track B test 13 more episodes until the daily request cap (`api_usage.jsonl`). Reported tokens exceed the 200K daily limit; not explained | 41 | 214,246 | 4,661 | 0 |
| 2026-12-22 | Groq (free) | gpt-oss-120b | Phase 3 baseline, Track B test 9 more episodes until the daily request cap (`api_usage.jsonl`). The 14:00 session failed at its first user turn (port 8081 held by another program, see `docs/decisions.md`) and was rerun at 14:25 | 41 | 109,898 | 4,854 | 0 |
| 2026-12-22 | Groq (free) | qwen3.8-27b | Phase 3 baseline, Track B test 13 more episodes until the daily request cap (`api_usage.jsonl`). Reported tokens exceed the 200K daily limit; not explained | 38 | 201,372 | 2,432 | 0 |
| 2026-12-23 | Groq (free) | gpt-oss-120b | Phase 3 baseline, Track B test 6 more episodes; stopped early when the laptop went on battery and into standby at 14:19 (connection errors, none saved) (`api_usage.jsonl`) | 30 | 91,992 | 8,186 | 0 |
| 2026-12-23 | Groq (free) | qwen3.8-27b | Phase 3 baseline, Track B test 5 more episodes until the 200K tokens-per-day limit (`api_usage.jsonl`) | 36 | 193,737 | 2,297 | 0 |
| 2026-12-24 | n/a | n/a | No daily run: task disabled for the day at Rohan's request (CPU needed) | 0 | 0 | 0 | 0 |
| 2026-12-25 | Groq (free) | gpt-oss-120b | Phase 3 baseline, Track B test 8 more episodes; stopped at "requests per day (RPD): Limit 100" after 31 recorded agent requests, not explained (`api_usage.jsonl`) | 31 | 74,787 | 5,393 | 0 |
| 2026-12-25 | Groq (free) | qwen3.8-27b | Phase 3 baseline, Track B test 2 more episodes (B-015 trials 1-2, each 16 requests and ~97K tokens: the model repeats a rejected update_event call) until the 200K tokens-per-day limit (`api_usage.jsonl`) | 32 | 193,632 | 2,720 | 0 |
| 2026-12-26 | Groq (free) | gpt-oss-120b | Phase 3 baseline, Track B test 15 more episodes until the daily request cap (`api_usage.jsonl`) | 66 | 163,437 | 9,659 | 0 |
| 2026-12-26 | Groq (free) | qwen3.8-27b | Phase 3 baseline, Track B test 6 more episodes until the 200K tokens-per-day limit (`api_usage.jsonl`) | 34 | 190,282 | 2,441 | 0 |
| 2026-12-27 | Groq (free) | gpt-oss-120b | Phase 3 baseline, Track B test 7 more episodes; the session was interrupted (Ctrl+C) at 14:15, so no `api_usage.jsonl` line; figures summed from the saved episodes in `trackB_test/results.jsonl`. Qwen did not run | 26 | 63,452 | 3,246 | 0 |
| 2026-12-28 | Groq (free) | gpt-oss-120b | Phase 3 baseline, Track B test 14 more episodes until the daily request cap (`api_usage.jsonl`) | 57 | 153,859 | 5,613 | 0 |
| 2026-12-28 | Groq (free) | qwen3.8-27b | Phase 3 baseline, Track B test 6 more episodes until the 200K tokens-per-day limit (`api_usage.jsonl`) | 36 | 191,931 | 2,884 | 0 |
| 2026-12-29 | n/a | n/a | No daily run: task disabled at Rohan's request | 0 | 0 | 0 | 0 |
| 2026-12-30 | n/a | n/a | No daily run: task still disabled | 0 | 0 | 0 | 0 |
| 2026-12-31 | Groq (free) | gpt-oss-120b | Phase 3 baseline, Track B test 24 more episodes until the daily request cap (`api_usage.jsonl`). Reported tokens exceed the 200K daily limit; not explained | 100 | 269,614 | 15,213 | 0 |
| 2026-12-31 | Groq (free) | qwen3.8-27b | Phase 3 baseline, Track B test 1 more episode; then B-019 failed 3 times with 413 "Request too large ... input tokens per minute (ITPM): Limit 7000" (a single request over the per-minute cap; none saved) (`api_usage.jsonl`) | 6 | 31,919 | 464 | 0 |
