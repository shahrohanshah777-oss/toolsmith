# Free-tier limits

Checked **2026-12-08** from the official pages listed. Free tiers change, so re-check before each phase that leans on a limit and record any change here with the date.

Status key: **confirmed** = read on the provider's official page; **unconfirmed** = official page did not show it or contradicts itself, must be read from Rohan's account; **reported** = third-party only.

## Kaggle (primary GPU)

| Item | Value | Status | Source |
|---|---|---|---|
| Accelerators | GPU T4 x2 (2 × 16 GB, sm75, no bf16), GPU P100 (16 GB), TPU | reported | third-party guides; official docs pages render client-side and could not be read |
| Weekly GPU quota | **30 h/week** | confirmed 2026-12-09 | Rohan's Kaggle → Settings → Quotas ("Kaggle GPU 00:00 / 30 hrs") |
| TPU quota | 20 h/week (not used by this project) | confirmed 2026-12-09 | same |
| Private datasets / models storage | 214.75 GB each | confirmed 2026-12-09 | same; can hold training checkpoints between sessions |
| "AI Models" credits | $10/day, $100/month | seen 2026-12-09 | same; not used: training data must not come from closed models (CLAUDE.md rule 3.4) |
| Max session length | 12 h (some guides say 9 h for GPU) | **unconfirmed** | same |
| Quota reset | weekly (Saturday 00:00 UTC per older guides; others say rolling) | **unconfirmed** | same |
| Output (`/kaggle/working`) | persisted as notebook output; size limit not read | unconfirmed | |
| Requirement | phone verification for GPU and internet access | reported | Rohan confirms his account is phone-verified |
| Accelerator access for this account | not available on 2026-12-08 and the morning of 2026-12-09; **fixed by Rohan on 2026-12-09** | observed | Rohan's account |

Planning consequence: jobs are split into chunks of at most 4 h that checkpoint and resume, so a 9 h or 12 h session limit does not matter. The 30 h/week quota matches the compute plan's assumption (24 h planned, 6 h slack). Checkpoints can be stored as private Kaggle datasets or models (214.75 GB), so a Hugging Face account is no longer required to save checkpoints, only to publish.

## Google Colab (backup GPU)

| Item | Value | Status | Source |
|---|---|---|---|
| Max runtime | "at most 12 hours, depending on availability and your usage patterns" | confirmed | https://research.google.com/colaboratory/faq.html |
| GPU type, idle timeout, quotas | not published ("Colab does not publish these limits") | confirmed (that they are unpublished) | same |
| Runtime Python | 3.13 (`/usr/lib/python3.13`) | observed 2026-12-08 | traceback from Rohan's Colab session |
| Free T4 session | obtained; ran the full Phase 0 probe (≥ 1.1 h of GPU stages) without disconnecting | observed 2026-12-08 | `results/phase0/t4_probe/` |

Planned as the backup platform, but **the only working GPU so far**: Rohan's Kaggle account cannot select an accelerator yet (2026-12-08). Since Colab's limits are unpublished, GPU jobs are kept to chunks of ≤ 2 h that save to Drive or the Hub and resume.

## Groq (open-weight API: teacher, simulated user, attacker, judge, large-model baseline)

The official rate-limits page shows one table, which it describes as "the base limits for the Developer plan" (Developer is paid). It does not show Free-plan numbers separately. Exact limits for an account are at https://console.groq.com/settings/limits.

Developer-plan table as published (RPM / RPD / TPM / TPD), https://console.groq.com/docs/rate-limits:

| Model | RPM | RPD | TPM | TPD | Lifecycle |
|---|---|---|---|---|---|
| `openai/gpt-oss-120b` | 30 | 1K | 8K | 200K | production |
| `openai/gpt-oss-20b` | 30 | 1K | 8K | 200K | production |
| `qwen/qwen3.8-27b` | 30 | 1K | 8K | 200K | preview ("may be discontinued at short notice") |

Notes:

- Limits apply **per model, per organization**, not per API key.
- `llama-3.1-8b-instant` and `llama-3.3-70b-versatile` were shut down on 2026-08-16; `qwen/qwen3.6-27b` on 2026-09-14 (https://console.groq.com/docs/deprecations). `gpt-oss-120b` is not deprecated.
- A third-party post (Activepieces, dated 2026-12-07) claims free-tier daily limits drop to **100 requests per model on 2026-12-14**. It cites no Groq source, and Groq's own pages do not mention it. Status: **reported only**. The compute plan includes a 100-RPD stress case.
- A third-party summary says cached tokens do not count towards rate limits. Not confirmed on an official page; to be measured in Phase 1.

**Free plan, measured 2026-12-09** from response headers (`x-ratelimit-limit-requests`, `x-ratelimit-limit-tokens`), with Rohan's free key:

| Model | Requests/day | Tokens/min | Tokens/day | Status |
|---|---|---|---|---|
| `openai/gpt-oss-120b` | 1,000 | 8,000 | **200,000** | confirmed (TPD from the 429 message on 2026-12-09: "tokens per day (TPD): Limit 200000") |
| `openai/gpt-oss-20b` | 1,000 | 8,000 | not in headers | same |
| `qwen/qwen3.8-27b` | 1,000 | 8,000 | not in headers | same; measured again 2026-12-10 (headers on a test request) |

**The cut to 100 requests/day happened.** On 2026-12-15 gpt-oss-120b stopped with "requests per day (RPD): Limit 100". One test request per model (16:40 IST) then returned these headers:

| Model | `x-ratelimit-limit-requests` | remaining | `x-ratelimit-reset-requests` | `x-ratelimit-limit-tokens` |
|---|---|---|---|---|
| `openai/gpt-oss-120b` | **100** | 5 | 22h48m | 8,000 |
| `openai/gpt-oss-20b` | **100** | 38 | 14h53m | 8,000 |
| `qwen/qwen3.8-27b` | **100** | 62 | 9h07m | 8,000 |

The reset times fit a budget that refills continuously, one request about every 14.4 minutes (24 h / 100): for example, 95 used × 14.4 min ≈ 22.8 h. That is an inference from three readings, not a documented rule. The token limits (8,000/min, 200,000/day) are unchanged.

**Token totals above the daily limit (unexplained).** On some days a model's reported usage went past 200,000 tokens without a daily-token 429: gpt-oss-120b on 2026-12-14 (260,459), 2026-12-19 (249,975) and 2026-12-20 (253,186), and qwen3.8-27b on 2026-12-20 (311,829) (`docs/compute_log.md`). Possible reasons: tokens the limiter doesn't count (such as cached prompts), or a rolling window. Neither is confirmed. In practice, the 100 requests a day are what cap Track B.

The reported cut to 100 requests/day had not happened as of 2026-12-09. **No prompt caching was visible.** On three Track A requests, the per-minute budget fell by the full prompt each time (about 2,300 tokens) and the responses reported no cached tokens. So every agent request pays for the whole system prompt and tool schemas.

Terms (Groq Services Agreement, last modified 2026-06-22, https://console.groq.com/docs/legal/services-agreement):

- §4.2: Groq may not train on customer inputs or outputs; the customer is responsible for its use of outputs. No clause found that forbids the customer from training models on outputs.
- §6.3(e): the customer may not use the services to "develop or improve products, services, or other offerings that are similar or compete with the Cloud Services". Our use (training a small agent for our own app) is not an inference cloud, but Rohan should make the call. See `docs/decisions.md`.
- Per-model terms also apply (§4.1). `gpt-oss-120b` / `gpt-oss-20b` weights are Apache 2.0.

## Hugging Face

| Item | Value | Status | Source |
|---|---|---|---|
| Private storage (free account) | 100 GB | confirmed | https://huggingface.co/docs/hub/storage-limits |
| Public storage (free account) | "best-effort" | confirmed | same |
| Spaces CPU Basic | 2 vCPU, 16 GB RAM, free; 50 GB non-persistent disk; sleeps when unused | confirmed | https://huggingface.co/docs/hub/spaces-overview, https://huggingface.co/pricing |
| Gradio/Docker Spaces on free accounts | one fetched summary said they need a paid plan except up to 2 Gradio Spaces on ZeroGPU; this contradicts the free CPU Basic row | **unconfirmed** | re-check before Phase 8 |

Rohan set up a Hugging Face account on 2026-12-21. A read token is in `.env` (`HF_TOKEN`, gitignored), and access to the gated `Salesforce/xlam-function-calling-60k` was granted (checked with the token on 2026-12-21).

## GitHub Actions (CI)

| Item | Value | Status | Source |
|---|---|---|---|
| Cost for public repos | "free and unlimited" on standard GitHub-hosted runners | confirmed | https://docs.github.com/en/actions/reference/runners/github-hosted-runners |
| Runner specs | `ubuntu-latest` / `windows-latest`: 4 CPU, 16 GB RAM, 14 GB SSD | confirmed | same |
| Job time limit | 6 h | confirmed | https://docs.github.com/en/actions/reference/limits |
| Cache | 10 GB per repo; artifact storage 500 MB (Free plan) | confirmed | same |

The repo must be **public** for free CI. Rohan has not confirmed a GitHub account for this project yet.
