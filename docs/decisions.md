# Decisions

One entry per decision: date, decision, reason. Decisions that change scope, quota use or the meaning of a result are made by Rohan; routine engineering choices are made by Claude and recorded here for review. Superseded entries are struck through, not deleted.

## Phase 0

### 2026-12-08: Development machine

**Decision:** Local development targets Windows 11 Home (10.0.26200), 13.8 GB RAM, AMD Ryzen 5 7530U (6 cores / 12 threads), integrated AMD Radeon graphics (no CUDA), Python 3.12 managed by `uv`. WSL 2 (Ubuntu) is available.
**Reason:** Confirmed in Phase 0 as CLAUDE.md asks. Every local step is CPU-only; GPU steps run on Kaggle.

### 2026-12-08: Platforms (Rohan)

**Decision:** Rohan has a phone-verified **Kaggle** account. **Groq**, **Hugging Face** and a public **GitHub** repo are not set up yet.
**Reason:** Rohan's answer. Groq is needed from Phase 1 (measuring prompt sizes and caching) and is essential from Phase 3. Hugging Face is needed by Phase 5 for checkpoints. GitHub is needed for CI and so the Kaggle launchers can clone the repo at a pinned commit.

### 2026-12-08: Publishing to the Hugging Face Hub (Rohan)

**Decision:** Decide later. Everything is built Hub-ready; training checkpoints go to **private** Hub repos (once an account exists) or to Kaggle notebook output.
**Reason:** Rohan's answer. Revisit in Phase 9.

### 2026-12-08: Base model: verify, then propose (Rohan); provisional status

**Decision:** Rohan chose "verify Qwen3.5-2B, then propose". Verification so far:

| Check | Qwen3.5-2B (`Qwen/Qwen3.5-2B`) | Source |
|---|---|---|
| Exists, post-trained | yes; a separate `-Base` exists | HF model card |
| License | Apache 2.0 | HF model card |
| Architecture | `Qwen3_5ForConditionalGeneration`; 24 layers, 18 Gated DeltaNet (linear attention) + 6 gated full attention; dense FFN; **has a vision encoder** (unused here) | `config.json` |
| Thinking | non-thinking by default for 2B; card warns 2B is "more prone to entering thinking loops" | HF model card |
| Native tool-call format | XML: `<tool_call><function=NAME><parameter=ARG>value</parameter></function></tool_call>`; tool results as `<tool_response>` in a user turn | rendered locally from the tokenizer (`results/phase0/chat_templates/`) |
| vLLM | supported since v0.17.0; parser `qwen3_coder`; text-only flag `--language-model-only`; T4 issues fixed recently (vLLM #66288, closed 2026-11-09) | vLLM releases and issues, HF card |
| Unsloth SFT on T4 | Unsloth **forces float32 (no autocast)** for `qwen3_5` on GPUs without bf16, because "Qwen3.5 GDN layers produce NaN grad norms in float16 training" | `unsloth==2026.12.4` source, `models/loader.py` |
| QLoRA | Unsloth: "not recommended … on the Qwen3.5 models"; use 16-bit LoRA | Unsloth docs |
| Unsloth GRPO | works only with `fast_inference=False` (no vLLM generation), so rollouts use slower HF generation | Unsloth RL guide |
| TRL assistant-only loss | TRL ships `qwen3_5_nothink_training.jinja` | `trl==1.19.0` |
| llama.cpp | supported; XML tool-call grammar fixed 2026-12-04 (#33134) | llama.cpp issues |

**Concern:** on a T4, training runs in fp32 (~8 TFLOPS against ~65 TFLOPS fp16 with tensor cores), and GRPO cannot use vLLM. Memory looks fine (about 5 GB for bf16 LoRA per Unsloth; roughly double in fp32), but **speed** may make GRPO at 2B impractical on the free quota.

**Candidates measured by the T4 probe** (`toolsmith/probe/`, `notebooks/00_*`):

1. `Qwen/Qwen3.5-2B`: preferred; newest official small Qwen (released 2026-03-02).
2. `Qwen/Qwen3.5-0.8B`: same family, about 2.5× less compute; CLAUDE.md's preferred fallback ("a smaller model from the same family").
3. `Qwen/Qwen3-1.7B`: different family, standard attention. Apache 2.0; trains in fp16 on T4; Unsloth GRPO can use vLLM; Hermes-style JSON tool calls (vLLM parser `hermes`). Included because it may be the only option where GRPO runs at a useful speed.

No newer official ~2B Qwen exists: Qwen3.6 and Qwen3.8 have no official small models as of 2026-12-08.

**Status: open.** Claude proposes a choice from the probe's measured seconds per step and peak memory; Rohan decides.

### 2026-12-08: Git

**Decision:** `git init` on `main`. Rohan sets `user.name` / `user.email` for this repo himself; the global identity is "Eval Runner".
**Reason:** Rohan's answer.

### 2026-12-08: Python and dependency management (routine)

**Decision:** Python 3.12 locally (`uv venv -p 3.12`). `requires-python = ">=3.11"` so Kaggle's interpreter works. `pyproject.toml` lists direct dependencies with lower bounds; exact pins live in `requirements*.txt`, generated with `uv pip compile`:

- `requirements.txt`: core runtime (CPU, all platforms).
- `requirements-dev.txt`: core + test and lint tools.
- `requirements-ml-cpu.txt`: CPU ML stack for smoke mode.
- `requirements-gpu-train.txt`: Kaggle/Colab training stack, i.e. what `unsloth==2026.12.4` resolves to.
- `requirements-gpu-rollout.txt` (`vllm==0.33.0`) and `requirements-gpu-serve.txt` (`vllm==0.34.0`).

**Reason:** CLAUDE.md rule 3.6 (pin exact versions), and Unsloth and vLLM pin conflicting torch versions, so they need separate environments.

### 2026-12-08: Correction: GPU stack pins come from Unsloth's metadata (routine; fixes an error)

**What went wrong:** the first probe notebook pinned `trl==1.19.0`, `transformers==5.27.0`, `datasets==5.2.0` and `torch` 2.15 next to `unsloth==2026.12.4`. Those were the newest releases, and their APIs had been checked, but Unsloth's declared dependencies had not. Unsloth 2026.12.4 requires `trl<=1.15.0`, `transformers<=5.17.0`, `torch<2.15.0` and `datasets<5`, so `pip install` failed on Colab.

**Decision:** pin only Unsloth and take the rest from the resolver: `uv pip compile` for linux x86_64, Python 3.12 and 3.13, giving torch 2.14.1, transformers 5.17.0, trl 1.15.0, peft 0.22.0, datasets 4.8.5. vLLM is resolved the same way:
- 0.33.0 is the newest that co-installs with Unsloth, used for GRPO rollouts;
- 0.33.1 and later need transformers > 5.17;
- serving uses 0.34.0 on its own, installed last.

**Consequence for smoke mode:** TRL 1.15 always computes the SFT and GRPO loss with a Triton kernel (`trl.kernels.ChunkedLogProbFunction`), which is `None` without Triton, i.e. on CPU and Windows. Smoke mode therefore stays on the newest TRL (1.19.0 with transformers 5.27.0), which has a CPU fallback. With TRL 1.15 the probe was run on CPU up to that kernel call: dataset prep, configs, trainer construction and GRPO generation all succeed, so the API calls are compatible. This version gap between smoke mode and GPU runs is a known limitation until Unsloth supports a newer TRL.

**Lesson applied from now on:** before pinning a library next to Unsloth or vLLM, resolve the full set with `uv pip compile` for the target platform.

### 2026-12-08: Lint, types and tests (routine)

**Decision:** `ruff` (lint + format), `mypy --strict` on `toolsmith/`, `pytest`. A test asserts that importing any `toolsmith` module does not import `torch`, `vllm`, `unsloth` or `trl`.
**Reason:** CLAUDE.md rules 3.7–3.8, and the rule that local code must not import GPU-only packages at import time.

### 2026-12-08: Task runner (routine)

**Decision:** Keep a `Makefile` (CI and WSL), but make every target a single `python -m …` or tool command, also listed in the README, so Windows users without `make` can run them directly.
**Reason:** `make` is not installed on Rohan's Windows machine; CLAUDE.md's layout includes a Makefile.

### 2026-12-08: CI (routine)

**Decision:** GitHub Actions, Python 3.12. Job 1 on `ubuntu-latest` and `windows-latest`: ruff, ruff format check, mypy, unit tests. Job 2 on `ubuntu-latest`: installs the CPU ML stack (`requirements-ml-cpu.txt`, torch `+cpu`) and runs the smoke tests. In Phase 0 these are the probe's SFT and GRPO stages on tiny random models (about 3 min locally).
**Reason:** Windows CI catches the CPU-only Windows constraints that Rohan's machine has; smoke mode is required on every push (CLAUDE.md rule 3.7).

### 2026-12-08: mypy and ML libraries (routine)

**Decision:** mypy treats torch, transformers, TRL, PEFT, datasets, Unsloth and vLLM as `Any` (`follow_imports = "skip"`).
**Reason:** They are lazily imported, not always installed, and their type hints change between versions. Without this, type-check results would depend on which of them are installed.

### 2026-12-08: Notes for later phases, found while verifying APIs (routine)

- `trl==1.19.0` `GRPOTrainer` takes `environment_factory`, `tools` and `rollout_func`, so it supports multi-turn environments natively. Phase 6 should check these before writing a custom rollout loop.
- TRL's `assistant_only_loss=True` works for both the `qwen3` and `qwen3_5` templates with plain TRL: TRL swaps in its own training templates with `{% generation %}` markers. Verified in CPU smoke mode; on GPU it is checked again under Unsloth by the probe.
- Qwen3 (not 3.5) thinks by default; every model is run with `enable_thinking=False`.

### 2026-12-08: Kaggle accelerator (routine)

**Decision:** Plan all GPU work for **T4** (sm75, fp16, no bf16), not the P100.
**Reason:** Unsloth and vLLM's Qwen3.5 work targets sm75+ (vLLM #66288 and Unsloth #7506 are T4 reports). P100 (sm60) support in current Triton-based kernels is not established. T4 x2 also allows the agent and a second model (e.g. the simulated user) on separate GPUs in one session.

## Open questions for Rohan (end of Phase 0)

1. **Base model:** choose after the T4 probe (see above).
2. **Groq terms §6.3(e):** do you accept that training a small agent from `gpt-oss-120b` outputs does not count as "develop[ing] … offerings that … compete with the Cloud Services"? The model license (Apache 2.0) allows it.
3. **Simulated user hosting:** see `docs/compute_plan.md` §3. At published limits, running the Track B simulated user on Groq cannot finish evaluations in a reasonable time. Proposal: serve the same open-weight user model next to the agent (T4 #2 on Kaggle), with the same prompt, weights and seed for every agent. This changes CLAUDE.md's "simulated user on Groq" and needs your OK.
