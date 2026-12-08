# Compute plan

Written 2026-12-08, Phase 0. **Every figure here is a planning estimate**, not a measurement. Estimates are replaced by measurements as they arrive: the T4 probe (GPU speed and memory), Phase 1 (real prompt sizes) and Phase 4 (tokens per example). Actual use is logged in `docs/compute_log.md`.

## 1. Budgets assumed

| Resource | Planning budget | Basis | Confirmed? |
|---|---|---|---|
| Kaggle T4 GPU | **30 h/week quota; plan at most 24 h/week**, keeping 6 h slack for reruns | third-party guides | no: read from Kaggle settings |
| Kaggle session | ≤ 9 h; jobs chunked to ≤ 4 h with checkpoint/resume | third-party guides | no |
| Groq, per model per day | 1,000 requests, **200,000 tokens**, 30 RPM, 8,000 TPM | Groq's published (Developer-plan) table | no: read from Groq settings |
| Groq stress case | 100 requests/day/model (unverified claim for 2026-12-14) | third-party post | no |
| Local CPU | unlimited, ~10 h/day usable for background jobs | Rohan's PC | — |

Groq's limits are per model, so separate models give separate daily budgets. Planned assignment: `gpt-oss-120b` = teacher + large-model baseline; `gpt-oss-20b` = attacker + judge; `qwen3.8-27b` (preview) = optional second reference model and overflow teacher.

## 2. GPU hours by phase (estimates)

The base-model choice changes these numbers a lot, because Qwen3.5 trains in fp32 on a T4 and its GRPO can't use vLLM (see `docs/decisions.md`). Two columns: an **fp16 + vLLM path** (e.g. Qwen3-1.7B) and an **fp32, no-vLLM path** (Qwen3.5-2B). The fp32 column assumes about 3× slower training and about 4× slower RL rollouts, a guess the probe will replace.

| Phase | Work | fp16 + vLLM | fp32, no vLLM |
|---|---|---|---|
| 0 | T4 feasibility probe, 3 candidates | 3 | 3 |
| 3 | Base model on Track A (test + dev), Track B (pass^k, k=4), BFCL sample | 6 | 6 |
| 5 | SFT: 1 main run (≈5k examples × 2 epochs) + ~5 ablations on dev + dev evals | 12 | 30 |
| 6 | GRPO: reward-weight tuning (short runs), main run (~300 steps), GRPO-from-base ablation, reward-hacking checkpoints, final test evals | 25 | 80+ |
| 7 | Serving targets during adaptive red-teaming | 6 | 6 |
| 8 | Serving variants, W4A16 calibration, structured-output ablation, load tests, router dev/test | 12 | 12 |
| **Total** | | **≈ 64 h ≈ 3 weeks of quota** | **≈ 137 h ≈ 6 weeks of quota** |

VLLM serving of the final model runs in fp16 in both paths (vLLM serves Qwen3.5 in fp16 on T4 per vLLM #66288). Only training is forced to fp32.

If the fp32 path is chosen, the first cuts inside phases would be: GRPO steps (300 → 150), the GRPO-from-base ablation, and SFT ablations limited to data size and xLAM mix-in.

## 3. API tokens by phase (estimates) and the main bottleneck

The binding Groq limit is **tokens per day (200K)**, not requests. Every agent call sends the system prompt and all ~14 tool schemas. Measured on the Phase 0 probe fixtures (`results/phase0/chat_templates/summary.json`): 6 strict tool schemas cost **1,051 prompt tokens** with the Qwen3.5 template (931 with Qwen3), about 175 per tool. 14 tools plus the system prompt are therefore estimated at **~2.6–3K tokens**, measured exactly on the real spec in Phase 1. Groq's models use a different tokenizer and chat format, so their counts will differ somewhat.

Per-unit estimates:

| Unit | Tokens (est.) |
|---|---|
| Large-model agent, one Track A case | ~4K |
| Large-model agent, one Track B episode (~6 agent calls, growing history) | ~27K |
| Simulated user, one Track B episode (~5 turns) | ~6K |
| Teacher, one batched request (20 examples' natural language) | ~6K |

What follows at 200K tokens/day/model:

| Job | Volume | Tokens | Days on one Groq model |
|---|---|---|---|
| Phase 4 teacher (4,000 single-turn + 1,000 multi-turn, batched by 20) | 250 requests | ~1.5M | ~8 (≈4 split over two models) |
| Large-model baseline, Track A (≈150 test + ≈300 dev) | 450 cases | ~1.8M | ~9 |
| Large-model baseline, Track B (50 test × k=4 + 60 dev × k=1) | 260 episodes | ~7M | **~35** |
| Simulated user, Track B, **per agent model evaluated** | ~440 episodes | ~2.6M | **~13 per model × ~6 models** |
| Phase 7 adaptive attacker (e.g. 20 goals × 10 attempts × 4 targets) | 800 requests | ~1.6M | ~8 |

Conclusions:

1. **The simulated user cannot run on Groq at this scale.** Proposal (needs Rohan's OK, since it changes CLAUDE.md): serve one fixed open-weight user model (a ~4B–8B instruct model, chosen in Phase 1) on the second T4 of a Kaggle T4 x2 session. Same weights, prompt, sampling settings and seed for every agent, including the large-model baseline. Estimated ≤ 1 GPU-hour per full Track B evaluation. Scripted user mode stays for CI.
2. **The large-model Track B baseline is the slowest job (~5 weeks of one model's budget).** It runs from the local PC as a resumable daily background job, starting the day the test set is committed, in parallel with Phases 4–6. Phase 1 measures two things that may shrink it: whether Groq's prompt caching removes the ~3K static prefix from the count (that would cut it ~2–3×), and the real schema size.
3. **In the 100-RPD stress case**, Track B on the large model is request-bound at ~16 episodes/day (similar to the token bound), and teacher batching still fits. The plan holds but stretches the timeline. Fallback: a self-hosted ~27B AWQ "large model" on T4 x2, as a decision for Rohan.

## 4. Week-by-week schedule (plan)

Weeks start Monday. GPU hours shown for the fp16 + vLLM path; the fp32 path adds about 3 weeks across Phases 5–6.

| Week of | Phase | GPU h | Groq | Notes |
|---|---|---|---|---|
| 2026-12-07 | 0: setup, T4 probe | 3 | — | Rohan: Groq key, HF and GitHub accounts, Kaggle quota |
| 2026-12-14 | 1: tools, simulator, spec | 0 | measure prompt size and caching | |
| 2026-12-21 | 1: scoring, episode runner, demo | 0 | small | |
| 2026-12-28 | 2: annotation tool; **Rohan writes test sets** | 0 | — | Rohan's writing time is the critical path |
| 2027-01-04 | 2: test sets committed + hashed; dev sets; eval CLI; BFCL | 2 | dev-set language (teacher) | |
| 2027-01-11 | 3: base baselines; large-model baseline starts (background, ~5 weeks) | 6 | 120b daily | |
| 2027-01-18 | 4: SFT data generation | 0 | teacher daily | |
| 2027-01-25 | 5: SFT main run + ablations | 12 | — | |
| 2027-02-01 | 6: env, reward, weight tuning | 8 | — | |
| 2027-02-08 | 6: GRPO main run, reward-hacking analysis | 12 | — | |
| 2027-02-15 | 6: ablation, final comparison; 7: red-team | 11 | attacker daily | large-model baseline done by now |
| 2027-02-22 | 8: serving, quantization, load test, router | 12 | — | |
| 2027-03-01 | 8: demo; 9: report, README | 0 | — | |

No week exceeds 24 GPU hours.
