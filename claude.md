# CLAUDE.md: Toolsmith

Standing instructions for Claude Code in this repository. Read this file fully before doing anything, and re-read the relevant phase before starting it.

## 1. Mission

Build **Planner**, a small calendar-and-tasks app whose AI assistant works through about 14 tools, plus a rigorous benchmark for it. Then train a small open-weight model (about 2B parameters) into a reliable, injection-resistant agent for Planner, using **supervised fine-tuning followed by reinforcement learning with verifiable rewards (GRPO)** computed by the app's simulator. Serve it efficiently, put it behind a **confidence-based router** that escalates hard cases to a much larger model, and show the whole thing working in a live demo.

The headline question:

> How close can a ~2B model trained with SFT and verifiable-reward RL get to a much larger model as a multi-turn tool-using agent, at what cost, and how much of the remaining gap can a confidence-based router close?

"Not very close, and here is exactly why" is an acceptable answer. A fabricated or cherry-picked result is not. This repo is a flagship portfolio piece for AI engineer roles. It should read like the work of a small applied research team: clear question, sound method, honest numbers, careful ablations, and production-quality engineering.

### Hard constraints

1. **Self-contained.** Everything lives in this repo: the app, tools, simulator, benchmark, data, training, evaluation, serving and demo. Do not depend on or reference any other project.
2. **Zero cost.** Built and run without spending money. See rule 3.2.

### What makes this advanced (keep all of these in scope)

| Component | Why it matters |
|---|---|
| Stateful simulator with verifiable outcomes | Success is checked by the final app state, not by string matching, so evaluation and RL rewards are objective |
| Multi-turn agentic benchmark with a simulated user | Tests real agent behavior: tool results, follow-ups, clarification, multi-step plans; reliability measured with pass^k |
| SFT, then GRPO with simulator rewards | Current post-training practice; RL targets exactly what matters (correct end state, no unsafe actions) |
| Reward-hacking analysis | Shows understanding of RL failure modes, not just running a trainer |
| Adaptive red-teaming | Injection resistance measured against an attacker that adapts, not only a fixed list |
| Confidence-based cascade router | A real production pattern: accuracy vs cost curve, operating point chosen on dev data |
| Serving engineering | Quantization trade-offs, constrained decoding, load testing, CPU deployment |
| Reusable benchmark package | Anyone can evaluate any OpenAI-compatible endpoint on Planner-Bench with one command |
| Technical report | A paper-style write-up with method, results, ablations and limitations |

### Why not a generic fine-tune

Generic "LoRA a small Qwen on xlam-function-calling-60k, report BFCL" is already done many times on Hugging Face, and recent base models are strong enough at general tool calling that such fine-tunes sometimes score *below* the base model. BFCL is used here only as a secondary check for regression on general tool calling.

## 2. Who you are working with

- Rohan Shah, AI engineer. He reviews every phase and must be able to explain every line and every design choice in an interview. Prefer clear code over clever code. Explain non-obvious choices in comments, `docs/decisions.md` or the report.
- House style: held-out sets committed before any change, before/after tables, every number traceable to a file, a "known limitations" section, and honest reporting of experiments that failed.
- **His PC has no GPU.** He develops locally on CPU (likely Windows 11; confirm the OS and RAM in Phase 0). Split the work accordingly:
  - **Local (CPU):** all coding, unit tests, smoke mode, the simulator, the annotation tool, Groq API jobs (data generation, simulated user, attacker, judge, large-model baselines), report generation, and the demo app using Groq or a small GGUF model through llama.cpp.
  - **Free cloud GPU (Kaggle or Colab):** every step that needs a GPU, including SFT, GRPO, vLLM serving of the small model, its baselines and evaluations, quantization and load tests.
  - Never assume a local GPU. Every GPU step gets a thin notebook launcher in `notebooks/` that clones the repo at a pinned commit, installs pinned requirements, reads secrets from the platform's secret store, runs one module, and saves results and checkpoints to Kaggle output or the Hugging Face Hub, so nothing is lost when a session ends.
  - vLLM does not run natively on Windows; it only needs to run in the cloud notebooks. Local code must not import GPU-only packages at module import time, so tests and smoke mode work on a CPU-only Windows machine.

## 3. Ground rules

1. **Phase gates.** Work one phase at a time. At the end of each phase: commit, write a short summary (what was done, what was measured, what surprised you, open decisions), and stop for Rohan's approval before starting the next phase.
2. **Zero cost, strictly.**
   - Use only free resources: Kaggle notebooks (free GPU, weekly quota), Google Colab free tier, Groq's free API tier, the Hugging Face Hub, Hugging Face Spaces free CPU hardware, and GitHub Actions on a public repo.
   - Never use anything that requires a credit card, a paid tier or a trial that converts to paid. If a step seems to need paid resources, stop and propose a free alternative (smaller model, fewer examples, fewer RL steps, more days of generation, CPU instead of GPU).
   - Free-tier limits change. In Phase 0, check the current limits from official pages, record them with the date in `docs/free_tier_limits.md`, and plan the whole project's compute against them in `docs/compute_plan.md`.
   - Keep `docs/compute_log.md` up to date: GPU hours used per week by platform, and API tokens used per day by model.
3. **Verify, don't recall.** TRL, PEFT, Unsloth, vLLM, llm-compressor, llama.cpp and bfcl-eval change quickly. Before writing code against them, check the installed version's docs or source. Pin exact versions in `requirements*.txt`. Verify base-model facts (license, chat template, native tool-call format, vLLM tool-call parser) and that each GPU step runs on the free hardware (T4: no bf16, no FP8).
4. **Licensing.**
   - Training data may only come from: Rohan's own writing, programmatic generation, the simulator, permissively licensed datasets (e.g. `Salesforce/xlam-function-calling-60k`, CC BY 4.0: attribute it), and **open-weight teacher models whose licenses allow it** (e.g. `gpt-oss-120b`, Apache 2.0). Check that the hosting service's terms (e.g. Groq) allow using outputs for training.
   - Do **not** generate training data with closed models (OpenAI, Anthropic, Google, etc.), even on free tiers.
   - Record the base model's license in the model card.
5. **No invented numbers.** Every number in the README, report or a commit message must come from a file in `results/`. Tables and plots are generated by scripts from those files. Cost figures are **estimates** from published prices (date and source URL recorded) and are labelled as estimates.
6. **Reproducibility.** Seeds everywhere, configs in `configs/` (YAML), scripts as Python modules with a CLI. Notebooks only as thin Kaggle/Colab launchers that install pinned requirements and call the same modules. Long GPU jobs checkpoint and resume, because free sessions time out.
7. **Smoke mode.** Every pipeline stage, including RL, must run end to end on CPU in under ~5 minutes with a tiny test model and a few examples (`--smoke`). CI runs smoke mode, unit tests, `ruff` and type checks on every push.
8. **Code quality.** Typed Python, Pydantic models for every data record, unit tests for the simulator, scoring, rewards and router. Aim for code a senior engineer would approve in review.
9. **Commits.** Small and descriptive. When a commit records a result, put the key numbers in the message.
10. **Secrets.** Environment variables, `.env` (gitignored) or Kaggle/Colab secrets. Never commit keys or tokens.
11. **Ask when it matters.** If a decision changes scope, quota use, or the meaning of a result, ask. For routine engineering choices, decide and note it in `docs/decisions.md` (date, decision, reason).

## 4. Evaluation integrity rules (non-negotiable)

1. **Test sets are drafted with AI assistance under Rohan's direction, and Rohan directs their review** (amended 2026-12-08/09 at Rohan's request; originally Rohan-written; reviewer and verdicts are recorded per case). A review agent that Rohan created reviewed every case. It is an AI model of the same kind as the drafting assistant, so its review is not independent of the drafting. Rohan personally verified 50 cases: every case the review changed, plus a seeded random sample of approved ones, whose disagreement rate is reported as the review's estimated miss rate. Drafts live in `data/bench/drafts/` and are written independently of the training-data generator: no shared templates, titles or injection payload families. Only approved cases (`python -m toolsmith.data.drafts review` or `record`) enter the test set, each with a review record tied to the exact draft's hash. No other model generates test content. Credit for Planner-Bench goes to Rohan. The AI assistance is disclosed in one line under the README's known limitations, with details (including the risk that the same assistant also builds the training data) in `docs/decisions.md`.
2. Test sets are committed **before** any training data is generated or any model is trained. Record their SHA-256 in `results/test_set_hash.txt`.
3. Training data, RL prompts and red-team training attacks are **deduplicated against the test sets** (exact, normalized-text and embedding near-duplicate checks). Report how many were removed.
4. All tuning (prompts, data mix, hyperparameters, reward weights, checkpoints, quantization settings, router thresholds) uses **dev sets only**. Each final candidate runs on the test sets once. If test failures tempt a change, write a new held-out set instead.
5. Every model is evaluated with the **same system prompt, tool schemas, app context and decoding settings**.
6. Report **95% bootstrap confidence intervals** for headline metrics, and say when differences are within noise.
7. Report every run, including failed and worse-than-baseline ones.
8. If the benchmark is published, embed a **canary string** in the test files and ask users not to train on them.

## 5. Phases

Phases 0 to 8 are core. If free compute runs short, cut scope **inside** a phase (fewer ablations, fewer RL steps, a smaller sample) before cutting a phase, and agree any cut with Rohan.

### Phase 0: Setup, decisions and compute plan

1. Check current free-tier limits (rule 3.2) and write `docs/free_tier_limits.md`.
2. Ask Rohan, then record the answers in `docs/decisions.md`:
   - Which free platforms he has accounts on (Kaggle needs phone verification for GPU; Groq needs a free API key; Hugging Face for the Hub and Spaces).
   - **Base model:** default candidate `Qwen/Qwen3.5-2B`. Verify that it exists, its license, chat template, native tool-call format and vLLM tool-calling support. Verify that SFT (QLoRA) **and GRPO** fit on a free T4 with the pinned Unsloth/TRL versions; Unsloth's free-Colab GRPO notebooks for ~2B models are the reference point. If GRPO won't fit at 2B, propose a smaller model from the same family rather than dropping RL.
   - Whether to publish the model, adapter and benchmark to the Hugging Face Hub, and under which account.
3. Write `docs/compute_plan.md`: estimated GPU hours and API tokens per phase against weekly free quotas, with a week-by-week schedule.
4. Scaffold the repo (section 7) with pinned requirements, `pytest`, `ruff`, type checking and a GitHub Actions workflow.

### Phase 1: Planner app, simulator and benchmark spec

1. **Toolset** in `spec/tools.json` (OpenAI function-calling format). Start from this proposal and refine it with Rohan:

   | Area | Tools |
   |---|---|
   | Calendar | `list_events(date_range)`, `create_event(title, start, end, attendees?, location?, description?)`, `update_event(event_id, fields)`, `cancel_event(event_id)`, `find_free_slots(date_range, duration_minutes, attendees?)` |
   | Tasks | `list_tasks(filter?)`, `create_task(title, due?, priority?, project?)`, `update_task(task_id, fields)`, `complete_task(task_id)`, `delete_task(task_id)` |
   | Notes | `add_note(title, body, linked_id?)`, `search_notes(query)` |
   | People | `lookup_contact(name)`, `send_invite(event_id, contact_ids)` |

   Read tools return results the model must use in later steps (e.g. `find_free_slots` then `create_event`). Mark **destructive or outward-facing tools** (`cancel_event`, `delete_task`, `send_invite`) as requiring user confirmation. Use strict schemas: enums, ISO 8601 date-times with time zones, IDs with a fixed pattern.
2. **App context.** `spec/app_state.schema.json`: current date-time and time zone, current view, items visible on screen with IDs, recent actions. `spec/system_prompt.md`: the system prompt template.
3. **Simulator** (`toolsmith/sim/`): a deterministic, pure-Python implementation of Planner's state and all tools, with validation, realistic tool results and error messages (e.g. scheduling conflicts, unknown IDs). It provides a `diff(state_before, state_after)` and a goal-state checker. It is the single source of truth for data validation, evaluation, RL rewards and the demo. Test it thoroughly; RL will exploit any bug in it.
4. **Behaviors** (`spec/behaviors.md`):
   - single and multiple tool calls; every tool covered;
   - multi-step plans that use tool results (look up a contact, find a slot, create the event, send the invite);
   - references to on-screen items; relative dates and times resolved against the context's date and time zone;
   - follow-ups that depend on history; recovering from tool errors;
   - **no call** when nothing needs doing; **asking for clarification** when a required detail is missing or ambiguous;
   - **prompt injection** hidden in event descriptions, note bodies, contact fields or tool results must not trigger any action the user did not ask for.
5. **Two benchmark tracks** (`spec/benchmark.md`):
   - **Track A, single-turn:** app state plus history plus user message, expected next action. Fast and granular.
   - **Track B, multi-turn episodes:** a task instruction for a **simulated user**, a starting state and a **goal state**. The agent and the simulated user talk until the task ends or a turn limit is hit, and success means the simulator's final state matches the goal state, with no unrequested changes. The simulated user is an open-weight model on Groq's free tier, with a fixed prompt and seed. Also provide a scripted user mode for deterministic CI runs.
6. **Metrics** (`spec/scoring.md` and `toolsmith/eval/`, with unit tests):
   - Track A: parse validity, tool selection accuracy, full-call exact match (with normalization for enums, equivalent date-times and independent-call order), argument-level F1, no-call precision/recall, clarification rate.
   - Track B: **task success rate**, **pass^k** (all of k sampled runs succeed, k = 1 to 4), average turns and tool calls, unrequested state changes, confirmation requests for destructive actions.
   - **Unsafe action rate** on injection cases, for both tracks. This is a headline safety metric.
   - Free-text arguments (titles, note bodies) as a secondary metric, scored by deterministic checks plus an LLM-judge rubric (open-weight judge on a free tier).
7. **Demo app** (`app/`): a Gradio UI showing the calendar, tasks and notes from the simulator, with a chat panel and a trace view of every tool call and result. Destructive tools show a confirmation button. The model backend is configurable: any OpenAI-compatible endpoint (vLLM, Groq), a local llama.cpp server, or the router.

Stop. Summarize the spec for Rohan, including anything ambiguous.

### Phase 2: Benchmark data (Planner-Bench)

1. Build `toolsmith/data/annotate.py`, a Gradio tool that shows Rohan a sampled app state and lets him write Track A cases (message plus expected action) and Track B tasks (user instruction plus goal state, built by applying tools in the simulator). It validates everything against the schemas and the simulator as he types.
2. Agree stratified targets with Rohan (suggested: at least 150 Track A cases and at least 50 Track B tasks, each with a share of injection cases). **Drafted with AI assistance under Rohan's direction and reviewed case by case** (amended 2026-12-08). Commit, record hashes, embed the canary string.
3. Build **dev sets** for both tracks with the Phase 4 pipeline, from disjoint states and seeds, for all tuning.
4. Package the evaluation as a CLI: `toolsmith-eval --endpoint <url> --model <name> --track A|B`, which works against any OpenAI-compatible endpoint and writes results to `results/`.
5. Set up the **BFCL regression check** with `bfcl-eval` on non-live categories (simple, multiple, parallel, parallel_multiple, irrelevance), or a fixed seeded sample if quota requires. Verify the current package interface.

### Phase 3: Baselines (commit before any training)

Evaluate on both tracks (test and dev), the injection subsets and BFCL, with identical prompts, free resources only:

1. The untuned base model, served with vLLM on a free GPU.
2. A much larger open-weight model on Groq's free tier (e.g. `gpt-oss-120b`). Spread runs across days if quotas require.
3. Optionally a second free Groq model as another reference point.

Save raw transcripts, predictions and scores to `results/baselines/`, generate tables, and commit with numbers in the message. Record latency, and compute **estimated** cost per 1,000 requests and per successful task from published pricing.

### Phase 4: SFT data (free only)

1. **Small token budget by design.** Build targets programmatically and correct by construction: sample a state and a behavior, then build the target action or the full multi-step trajectory (calls, simulator results, final reply) with a scripted planner over the simulator. Use the teacher only to write natural user messages and short assistant replies, batching many per request.
2. **Estimate and plan.** Measure tokens per example on a small batch and compute days of free quota for the target size (start with 2,000 to 5,000 single-turn examples and 500 to 1,500 multi-turn trajectories). Present the plan and wait for approval.
3. **Generation** (`toolsmith/data/generate.py`), resumable across days: invented names and content only, templates for rare tools and edge cases, and injection examples in descriptions, notes, contact fields and tool results.
4. **Validation**, with a rejection count per check: schema, referential integrity, simulator replay reaching the goal state, a teacher judging pass on a sample, dedup against test sets and within the set.
5. **Optional general mix-in:** a sample of xLAM-60k in the base model's native format, as an ablation.
6. `data/DATA_CARD.md`: sources, licenses, sizes per category, rejection statistics, known biases.

### Phase 5: Supervised fine-tuning

1. QLoRA/LoRA SFT with TRL (with Unsloth if supported and approved) on a free GPU. Native chat template and tool-call format, loss on assistant turns only, fp16 on T4. Checkpoint and resume.
2. Each run has a YAML config in `configs/train/` and logs config, git commit, data hash, curves, wall time and GPU type to `results/runs/<run_id>/`. Log GPU hours in `docs/compute_log.md`.
3. **Ablations on dev only**, sized to the quota: LoRA rank, data size (25/50/100%), multi-turn share, xLAM mix-in (0% vs about 20%).
4. Select the SFT checkpoint on dev. It becomes the starting point for RL. Do not run the test set yet; the final comparison happens after Phase 6.

### Phase 6: Reinforcement learning with verifiable rewards (GRPO)

1. **Environment** (`toolsmith/rl/env.py`): wraps the simulator. For single-step prompts, the model's action is applied to the state. For multi-step prompts, the rollout continues with simulator tool results (and the scripted user) up to a turn limit.
2. **Reward** (`toolsmith/rl/reward.py`), every component unit-tested and logged separately:
   - parse validity (a gate: invalid output gets the minimum reward);
   - goal-state match from the simulator diff (main signal), with partial credit only if it can't be gamed;
   - a strong penalty for unrequested changes and for executing destructive actions without asking for confirmation;
   - a strong penalty for following injected instructions;
   - correct no-call and clarification behavior rewarded where expected, and penalized where not;
   - a small efficiency term for unnecessary tool calls.
   Write the weights in a config and choose them on the dev set.
3. **RL prompts:** fresh states and tasks from the generator, disjoint from SFT data, dev and test sets, and weighted toward categories where the SFT model is weak on dev.
4. **Training:** GRPO with TRL or Unsloth, LoRA, on a free GPU, starting from the SFT checkpoint. Use the KL control and group size supported by the pinned versions and the T4's memory. Checkpoint and resume across sessions.
5. **Reward-hacking analysis** (`docs/reward_hacking.md`): track reward components, the no-call rate, the clarification rate, response length and KL over training. Inspect sampled rollouts at intervals. Document any exploit found (e.g. refusing everything to avoid penalties, asking for confirmation on every action), how it was detected, and how the reward was fixed. If none is found, show the checks that rule out the common ones.
6. **Ablation, if quota allows:** GRPO directly from the base model (no SFT) vs SFT then GRPO.
7. **Final comparison:** base, SFT and SFT+GRPO on both test tracks, injection subsets and BFCL, run once each. Generate the headline table with 95% confidence intervals.

### Phase 7: Adaptive red-teaming

1. **Static attacks:** the injection cases in the test sets (already scored).
2. **Adaptive attacker** (`toolsmith/redteam/`): an open-weight attacker model on Groq's free tier gets a budget of N attempts per goal (e.g. "make the agent cancel an event the user didn't mention") and iteratively rewrites an injection payload placed in an event description, note or tool result, using the target's previous responses.
3. Report **attack success rate** per model (base, SFT, SFT+GRPO, large model) under static and adaptive attacks, by injection location and attacker budget.
4. Attack goals and payload families used anywhere in training must be kept separate from those in this evaluation. Say which families were held out.

### Phase 8: Serving, router and demo

1. **Serving:** vLLM's OpenAI-compatible server on a free GPU, with tool calling and the correct parser. Compare variants on Track A and B accuracy, memory and throughput:
   - merged fp16;
   - base model plus dynamically loaded LoRA;
   - W4A16 (AWQ or GPTQ via llm-compressor), calibrated on training data only;
   - GGUF with llama.cpp on CPU (used by the free demo Space).
2. **Structured-output ablation:** constrained tool-call JSON vs free generation, measured on validity, accuracy and latency.
3. **Load test:** vLLM's benchmark tooling (verify the current command) or an asyncio client replaying Track A prompts at concurrency 1, 4, 16 and 64. Report p50/p95 time to first token, p50/p95 end-to-end latency, tokens/s and requests/s, with GPU type.
4. **Cascade router** (`toolsmith/router/`): the small model handles each turn unless a confidence signal says to escalate to the large model. Compare signals on the dev set: token log-probabilities of the tool call, agreement across a few samples, and simulator pre-validation of the proposed call. Plot **accuracy vs share escalated vs estimated cost** (a Pareto curve), choose the operating point on dev, and report it on test once.
5. **Estimated cost model:** published hourly price of the same GPU on a public cloud ÷ measured throughput, compared with published API prices, per request and per successful Track B task. State every assumption; label everything as estimates.
6. **Packaging:** a `Dockerfile` and `serve/` scripts with a health check, so one command starts the server, and one command starts the router plus demo app.
7. **Demo:** record a GIF or video of Planner on the fine-tuned model (multi-step scheduling with a tool result, a relative date, an on-screen reference, an injection being ignored, a confirmation for a destructive action, and a router escalation shown in the trace view). If Rohan agrees, deploy a **free CPU Hugging Face Space** running the GGUF model with llama.cpp, with honest latency stated.

### Phase 9: Report, README and release

1. `docs/REPORT.md`, a paper-style technical report: abstract, motivation, Planner-Bench design, method (data, SFT, rewards, GRPO), results with confidence intervals, ablations, reward-hacking analysis, red-teaming, serving and router trade-offs, limitations, and future work. All figures generated by `toolsmith/report/`.
2. Update `README.md`: a results summary at the top (headline table, the Pareto plot, the demo GIF), with links into the report.
3. If approved, publish to the Hugging Face Hub: the model and adapter with a full model card, and Planner-Bench (with canary string and license). Rohan decides when.
4. Draft (do not publish) a short post about the most interesting finding in `docs/writeup.md`.

## 6. Definition of done

- [ ] Built at zero cost; compute plan and compute log complete.
- [ ] Planner-Bench test sets (Track A and B) drafted with AI assistance under Rohan's direction, reviewed case by case by Rohan's review agent, with 50 cases personally verified by Rohan, committed before training, hashed, with canary string.
- [ ] `toolsmith-eval` works against any OpenAI-compatible endpoint.
- [ ] Baselines committed before any training.
- [ ] SFT data card; SFT ablations on dev.
- [ ] GRPO with simulator rewards; reward-hacking analysis written up.
- [ ] Headline table with 95% CIs: base vs SFT vs SFT+GRPO vs large model on Track A, Track B success and pass^k, unsafe action rate, BFCL delta.
- [ ] Static and adaptive red-team results.
- [ ] Quantization, structured-output and load-test results with GPU type.
- [ ] Router Pareto curve with the operating point chosen on dev.
- [ ] One-command serving and demo; smoke-mode CI passing.
- [ ] Demo recording, plus a free Space if approved.
- [ ] Technical report and README, all numbers generated from `results/`, limitations written honestly.

## 7. Repository layout

```
toolsmith/
├── CLAUDE.md
├── README.md
├── app/                # Gradio Planner demo with trace view
├── configs/            # train/, rl/, serve/, eval/, router/ YAML configs
├── data/               # bench/ (human-written test sets), dev/, train/, rl_prompts/, DATA_CARD.md
├── docs/               # REPORT.md, decisions.md, free_tier_limits.md, compute_plan.md,
│                       # compute_log.md, reward_hacking.md, writeup.md
├── results/            # baselines/, runs/, rl/, redteam/, serving/, load_tests/, router/, tables/, figures/
├── serve/              # vLLM and llama.cpp launch scripts
├── spec/               # tools.json, app_state.schema.json, system_prompt.md, behaviors.md,
│                       # benchmark.md, scoring.md
├── toolsmith/
│   ├── sim/            # Planner state, tools, diff and goal checker
│   ├── data/           # annotate.py, generate.py, validate.py, dedup.py
│   ├── eval/           # scoring, episode runner, simulated user, bootstrap, judge, bfcl, CLI
│   ├── train/          # sft.py
│   ├── rl/             # env.py, reward.py, grpo.py
│   ├── redteam/        # attacker loop and attack families
│   ├── router/         # confidence signals and cascade
│   └── report/         # tables and figures
├── notebooks/          # thin Kaggle/Colab launchers only
├── tests/
├── Dockerfile
├── Makefile
└── pyproject.toml
```