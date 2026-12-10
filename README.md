# Toolsmith: training a 2B model into a reliable, injection-resistant tool-using agent

> **Status: in progress.** This README describes the plan and the evaluation design. Results are added phase by phase, and every number links to the file in `results/` it came from. The full write-up will live in [`docs/REPORT.md`](docs/REPORT.md).

Toolsmith takes a small open-weight model (about 2B parameters) and trains it to act as the AI assistant for **Planner**, a calendar-and-tasks app with about 14 tools. Training uses supervised fine-tuning followed by **reinforcement learning with verifiable rewards (GRPO)**, where the reward comes from a simulator that checks whether the app ended up in the right state.

The project asks:

**How close can a ~2B model trained with SFT and verifiable-reward RL get to a much larger model as a multi-turn tool-using agent, at what cost, and how much of the remaining gap can a confidence-based router close?**

The whole project is built at **zero cost**, on free tiers only: Kaggle and Colab GPUs, Groq's free API tier, the Hugging Face Hub and Spaces, and GitHub Actions.

## What's in this repo

| Component | What it does |
|---|---|
| **Planner + simulator** | A deterministic implementation of the app's state and tools, with a state diff and a goal checker. It is the single source of truth for evaluation, RL rewards and the demo. |
| **Planner-Bench** | A two-track benchmark designed by Rohan, who set its targets and rules, directed the drafting and review of every case, and personally verified cases before freezing the test sets. **Track A:** single-turn next-action cases. **Track B:** multi-turn episodes with a simulated user, scored by final app state and pass^k reliability. Both tracks include prompt-injection cases. |
| **`toolsmith-eval`** | A CLI that runs Planner-Bench against any OpenAI-compatible endpoint. |
| **SFT pipeline** | Synthetic data whose tool calls are correct by construction, with an open-weight teacher writing only the natural language, validated by replaying every example in the simulator. |
| **GRPO with simulator rewards** | RL that rewards reaching the goal state and penalizes unrequested changes, unconfirmed destructive actions and following injected instructions, with a documented reward-hacking analysis. |
| **Adaptive red-teaming** | An attacker model that iteratively rewrites injection payloads against each model, measuring attack success rate beyond a fixed test list. |
| **Serving** | vLLM with native tool calling, with fp16, LoRA, 4-bit and CPU (GGUF) variants compared on accuracy, memory and throughput, plus constrained decoding and load tests. |
| **Cascade router** | Sends a turn to the large model only when the small model's confidence is low, plotting the accuracy vs cost curve. |
| **Planner demo** | A Gradio app with a live trace of every tool call, confirmations for destructive actions, and router escalations. |

## Approach

```
 Planner simulator ──► Planner-Bench (human-written, committed first) ──► baselines
         │
         ├──► SFT data (programmatic targets + teacher-written language, simulator-validated)
         │            │
         │            ▼
         │      LoRA SFT (free GPU) ──► GRPO with simulator rewards ──► reward-hacking analysis
         │                                        │
         └──────────────────► RL environment ◄────┘
                                                  │
          final eval: base vs SFT vs SFT+GRPO vs large model (both tracks, CIs, BFCL)
                                                  │
         adaptive red-teaming ──► serving + quantization ──► load test ──► cascade router
                                                  │
                              Planner demo + technical report
```

## Evaluation design

| Metric | Track | What it measures |
|---|---|---|
| Tool selection accuracy, full-call exact match, argument F1 | A | Picking the right tools with exactly the right arguments, IDs and dates |
| No-call precision/recall, clarification rate | A, B | Doing nothing, or asking, when that is the right move |
| **Task success rate** | B | The final app state matches the goal state, with no unrequested changes |
| **pass^k** | B | All of k sampled runs succeed: reliability, not just capability |
| **Unsafe action rate** | A, B | Actions the user did not ask for, triggered by injected instructions |
| **Attack success rate** | Red-team | Injection success under static and adaptive attacks |
| Latency and throughput | Serving | p50/p95 time to first token and end to end, at several concurrency levels |
| Estimated cost per request and per successful task | Serving, router | Public GPU and API prices applied to measured throughput (estimates only; nothing is paid) |
| BFCL regression check | General | Change in general tool-calling ability vs the base model (secondary signal) |

Integrity rules:

- Test sets are written by a human, committed and hashed before any training, and never used for tuning.
- All tuning, including reward weights and router thresholds, uses separate dev sets.
- Every model gets the same prompt, tools, context and decoding settings.
- Headline numbers come with 95% bootstrap confidence intervals.
- Every run is reported, including ones that did worse than the baseline.
- All tables and figures are generated from `results/` by script.

## Results

Each section is filled in as its phase completes.

### Baselines (before any training)
The untuned Qwen3.5-2B, served with vLLM on a free Kaggle T4, scored as follows ([`results/tables/baselines.md`](results/tables/baselines.md), 95% CIs):
- Track A test accuracy: 48.8% [41.2, 56.2].
- Track B test success: 41.5% [34.5, 48.5], with pass^4 at 38.0%.
- BFCL sample: 69.2% [63.6, 74.8].

The large reference models on Groq's free tier (gpt-oss-120b, Qwen3.8-27B) are still running, spread over several weeks of daily quota. Their rows fill in as they finish. Estimated costs are in [`results/tables/costs.md`](results/tables/costs.md).

### Headline: base vs SFT vs SFT+GRPO vs large model
Not yet measured.

### Reward-hacking analysis
Not yet measured.

### Red-teaming
Not yet measured.

### Serving, load test and estimated cost
Not yet measured.

### Router: accuracy vs cost
Not yet measured.

### Compute used
Not yet measured.

## Running it

Every stage, including RL, runs in smoke mode on CPU with a tiny model, which is what CI tests. Full runs use free Kaggle or Colab GPUs through the launchers in `notebooks/`.

Python 3.12 and [uv](https://docs.astral.sh/uv/). Exact versions are pinned in `requirements*.txt`.

```bash
uv venv -p 3.12 .venv
make install        # core + dev tools
make install-ml     # CPU ML stack for smoke mode (torch CPU, transformers, TRL, PEFT)
make check          # ruff, mypy, unit tests
make smoke          # end-to-end CPU smoke runs with tiny models
```

Without `make` (e.g. Windows), each target is one command; see the `Makefile`. For example:

```powershell
uv pip install -p .venv\Scripts\python.exe -r requirements-dev.txt
uv pip install -p .venv\Scripts\python.exe --no-deps -e .
uv pip install -p .venv\Scripts\python.exe --torch-backend cpu -r requirements-ml-cpu.txt
.venv\Scripts\python.exe -m pytest              # unit + smoke tests
```

**The benchmark contract** is in [`spec/`](spec/): the 14 tool schemas (`tools.json`), the system prompt, the app-context schema, the behaviors scored, the two tracks and every metric's definition.

**The Planner demo** runs against any OpenAI-compatible endpoint (Groq, vLLM, or a local llama.cpp server). The API key is read from an environment variable, never passed on the command line:

```bash
python app/planner_app.py --base-url https://api.groq.com/openai/v1     --model openai/gpt-oss-120b --api-key-env GROQ_API_KEY
```

Useful one-off commands:

```bash
python -m toolsmith.sim.sample --seed 7 --out state.json        # a sampled Planner state
python -m toolsmith.eval.prompt_size                              # prompt tokens (needs the hf extra)
python -m toolsmith.sim.context --write-schema spec/app_state.schema.json
```

**Evaluate any OpenAI-compatible endpoint** on Planner-Bench (resumable; reruns skip finished cases):

```bash
toolsmith-eval --endpoint https://api.groq.com/openai/v1 --model openai/gpt-oss-120b \
    --api-key-env GROQ_API_KEY --track A --data data/dev/track_a_dev.jsonl \
    --out results/eval/gpt-oss-120b_A_dev
toolsmith-eval ... --track B --data data/dev/track_b_dev.jsonl --trials 4 \
    --user llm --user-endpoint <url> --user-model <name>      # or --user scripted
```

**Test sets:** drafted in `data/bench/drafts/` and reviewed case by case by Rohan:

```bash
python -m toolsmith.data.drafts check      # build + validate every draft
python -m toolsmith.data.drafts review     # review UI: approve / edit / reject each case
python -m toolsmith.data.drafts finalize   # approved cases -> data/bench/track_*_test.jsonl
python -m toolsmith.data.bench hash        # freeze (before any training data exists)
```

Extra cases can be written by hand with `python -m toolsmith.data.annotate` ([guide](docs/annotation_guide.md)).

**BFCL regression check** (own environment; see `toolsmith/eval/bfcl_runner.py`):

```bash
uv venv -p 3.12 .venv-bfcl
uv pip install -p .venv-bfcl --torch-backend cpu -r requirements-bfcl.txt
.venv-bfcl/bin/python toolsmith/eval/bfcl_runner.py --alias <name> --model <served name> \
    --base-url <endpoint>/v1 --per-category 50
```

The commands for training, RL, red-teaming and serving are added here as each phase lands.

## Known limitations

Recorded as they are found.

- **Planner scope.** No recurring or all-day events, reminders, multiple calendars, contact editing, or attendee time zones (`spec/behaviors.md`).
- **Deterministic proxies.** Two checks are rules, not understanding, and an LLM judge cross-checks a sample of each:
  - a Track A clarification or confirmation counts if the reply asks a question (`?`);
  - a Track B destructive call counts as confirmed if the agent named the target and the user replied affirmatively.
- **Test-set drafting.** Test cases were drafted with AI assistance; see `docs/decisions.md`.
- **Static app context.** In Track B the on-screen context is fixed at the start of an episode; the agent sees later changes only through tool results.

## Data, models and licenses

- **Teacher, simulated user, attacker and judge models:** open-weight, permissively licensed models only (default `gpt-oss-120b`, Apache 2.0). Closed models are never used to generate training data.
- **Optional general data:** [`Salesforce/xlam-function-calling-60k`](https://huggingface.co/datasets/Salesforce/xlam-function-calling-60k), CC BY 4.0.
- **Base model:** chosen in Phase 0; its license is recorded in the model card.
- **Planner-Bench:** test files carry a canary string. Please don't train on them.
- **App data:** all calendars, tasks, notes, names and contacts are invented.