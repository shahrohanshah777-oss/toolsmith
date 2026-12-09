# Compute plan

Written 2026-12-08, Phase 0; §2 revised the same day with T4 probe measurements. **Every figure here is a planning estimate**, not a measurement, except where marked measured. Estimates are replaced by measurements as they arrive: the T4 probe (GPU speed and memory), Phase 1 (real prompt sizes) and Phase 4 (tokens per example). Actual use is logged in `docs/compute_log.md`.

## 1. Budgets assumed

| Resource | Planning budget | Basis | Confirmed? |
|---|---|---|---|
| Kaggle T4 GPU | **30 h/week quota; plan at most 24 h/week**, keeping 6 h slack for reruns | third-party guides | no: read from Kaggle settings |
| Kaggle session | ≤ 9 h; jobs chunked to ≤ 4 h with checkpoint/resume | third-party guides | no |
| Groq, per model per day | 1,000 requests, **200,000 tokens**, 30 RPM, 8,000 TPM | Groq's published (Developer-plan) table | no: read from Groq settings |
| Groq stress case | 100 requests/day/model (unverified claim for 2026-12-14) | third-party post | no |
| Local CPU | unlimited, ~10 h/day usable for background jobs | Rohan's PC | — |

Groq's limits are per model, so separate models give separate daily budgets. Planned assignment: `gpt-oss-120b` = teacher + large-model baseline; `gpt-oss-20b` = attacker + judge; `qwen3.8-27b` (preview) = optional second reference model and overflow teacher.

## 2. GPU hours by phase (estimates from measured T4 speed)

Revised 2026-12-08 after the T4 probe (`results/phase0/t4_probe/summary.md`). The first version of this section assumed Qwen3.5 would be 3–4× slower than an fp16 model and could not use vLLM rollouts; both guesses were wrong (see `docs/decisions.md`, "T4 probe results"). The hours below are **estimates** built from measured speeds plus the assumptions listed.

Measured inputs (one T4):

| | Qwen3.5-2B | Qwen3-1.7B |
|---|---|---|
| SFT throughput (tokens/s, seq ≤ 2,048) | 1,093.5 | 2,209.6 |
| GRPO s/step, all rows trained (2 prompts × 8 completions, ~1.3K tokens per sequence) | 31.9 | 20.9 |

Assumptions:

- **SFT:** main run = 5,000 examples × 2 epochs at ~3.8K tokens each ≈ 38M tokens. Revised in Phase 1: the real prompt prefix (system prompt + app context + 14 tool schemas) measures 3,399 tokens on average with the Qwen3.5 template (`results/phase1/prompt_size.json`; 3,387 before one sentence was added to the system prompt on 2026-12-09), plus ~400 tokens of conversation. Qwen3's template is ~10% shorter (1,413 vs 1,567 tokens per probe example). Ablations: 4 runs (rank, data size, multi-turn share, xLAM mix-in) at 1 epoch ≈ 2 main runs. Dev evals ≈ 2 h.
- **GRPO:** step cost scales with tokens per sequence. Phase 6 sequences ~5K tokens (3.4K prefix plus a multi-step trajectory) vs ~1.3K in the probe, so ×3.9: ≈ 124 s/step for the 2B. Steps: reward-weight tuning 4 × 50, main run 300, GRPO-from-base ablation 150, total 650. Evals at checkpoints and the final comparison ≈ 6 h. vLLM rollouts may lower this; their full-row cost was not measured, so no saving is assumed.
- Linear scaling with tokens is itself an assumption: full-attention cost grows faster than linearly with length, while the 2B's linear-attention layers do not.

| Phase | Work | Qwen3.5-2B | Qwen3-1.7B |
|---|---|---|---|
| 0 | T4 probe, 3 candidates (measured stage time; installs not timed) | 1.1 | 1.1 |
| 2 | Eval CLI checks, BFCL setup | 2 | 2 |
| 3 | Base model on Track A (test + dev), Track B (pass^k, k=4), BFCL sample | 6 | 6 |
| 5 | SFT: main 9.7 h, ablations 19.3 h, dev evals 2 h (Qwen3-1.7B column not revised) | 31 | 12 |
| 6 | GRPO: 650 steps 22.4 h, evals 6 h (Qwen3-1.7B column not revised) | 28 | 18 |
| 7 | Serving targets during adaptive red-teaming | 6 | 6 |
| 8 | Serving variants, W4A16 calibration, structured-output ablation, load tests, router dev/test | 12 | 12 |
| **Total** | | **≈ 86 h ≈ 3.6 weeks at 24 h/week** | (≈ 57 h before the Phase 1 revision) |

Phases 3, 7 and 8 are serving work (vLLM, fp16), where the 2B measured faster than Qwen3-1.7B (5.01 vs 2.75 requests/s at concurrency 16), so they are kept equal rather than adjusted.

If the 2B runs over budget, the first cuts inside phases are: GRPO steps (300 → 150), the GRPO-from-base ablation, and SFT ablations limited to data size and xLAM mix-in (about −20 h together: 5.2 + 5.2 + 9.7). A cheaper lever is the prompt itself: the 14 schemas cost 2,800 tokens, and every training sequence pays them.

**Platform risk:** Rohan's Kaggle account cannot select a GPU yet (2026-12-08), and the 24 h/week budget is a Kaggle number. The probe ran on free Colab, whose limits are unpublished. Until Kaggle works, every GPU job is planned in chunks of ≤ 2 h that save to Google Drive or the Hub and resume.

## 3. API tokens by phase (estimates) and the main bottleneck

The binding Groq limit is **tokens per day (200K)**, not requests. Every agent call sends the system prompt and all ~14 tool schemas. Measured on the Phase 0 probe fixtures (`results/phase0/chat_templates/summary.json`): 6 strict tool schemas cost **1,051 prompt tokens** with the Qwen3.5 template (931 with Qwen3), about 175 per tool. 14 tools plus the system prompt are therefore estimated at **~2.6–3K tokens**, measured exactly on the real spec in Phase 1. Groq's models use a different tokenizer and chat format, so their counts will differ somewhat.

Per-unit estimates:

| Unit | Tokens (est.) |
|---|---|
| Large-model agent, one Track A case | ~4K (prefix measured at 3.4K with the Qwen3.5 template; Groq's tokenizers differ) |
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

Weeks start Monday. GPU hours for Qwen3.5-2B (the proposed base model).

| Week of | Phase | GPU h | Groq | Notes |
|---|---|---|---|---|
| 2026-12-07 | 0: setup, T4 probe | 1.1 (done, Colab) | — | Rohan: base model, Groq key, HF account, Kaggle GPU access |
| 2026-12-14 | 1: tools, simulator, spec | 0 | measure prompt size and caching | |
| 2026-12-21 | 1: scoring, episode runner, demo | 0 | small | |
| 2026-12-28 | 2: annotation tool; **Rohan writes test sets** | 0 | — | Rohan's writing time is the critical path |
| 2027-01-04 | 2: test sets committed + hashed; dev sets; eval CLI; BFCL | 2 | dev-set language (teacher) | |
| 2027-01-11 | 3: base baselines; large-model baseline starts (background, ~5 weeks) | 6 | 120b daily | |
| 2027-01-18 | 4: SFT data generation | 0 | teacher daily | |
| 2027-01-25 | 5: SFT main run + 1 ablation | 15 | — | |
| 2027-02-01 | 5: remaining ablations, dev evals; 6: env, reward (CPU) | 16 | — | |
| 2027-02-08 | 6: reward-weight tuning, GRPO main run, reward-hacking checks | 17 | — | |
| 2027-02-15 | 6: GRPO-from-base ablation, final comparison; 7: red-team | 11 + 6 | attacker daily | large-model baseline done by now |
| 2027-02-22 | 8: serving, quantization, load test, router | 12 | — | |
| 2027-03-01 | 8: demo; 9: report, README | 0 | — | |

No week exceeds 24 GPU hours. Phases 1–4, and Rohan's test-set writing, set the calendar; GPU work is not the critical path.
