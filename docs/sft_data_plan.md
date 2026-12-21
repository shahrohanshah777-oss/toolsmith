# SFT data plan (Phase 4.2, for approval)

Status: **approved by Rohan on 2026-12-10.** He chose option A (4,000 single-turn, 1,000 multi-turn), approved expanding the content pools with the teacher, and kept the xLAM ablation, which needs a Hugging Face account.

## Progress

**2026-12-10**

1. **Content pools** (`data/train/pools.json`): 298 tasks, 183 events, 62 notes and 68 note requests, from 40 teacher requests. The file's `meta` counts every rejection.
   - **Test overlap:** 10 generated items occurred in test-case text and were dropped.
   - **Shape problems:** items were dropped for date or time words in task and event names (21), and for note titles not built from the note's facts (34). The prompt was then fixed, and 54 more note requests were generated.
   - **Hand-written pools:** the same test-text check flagged 6 of the hand-written items as occurring in test cases ("renew the parking permit", "Book club", "Vendor demo", "Security training", "Garden plan", the cabin wifi note). They were replaced, and a test keeps every pool clear of test text.
   - **Task titles:** generated tasks now use the user's own phrase as the title. The teacher's short titles read like telegrams ("Buy gifts parents").
2. **Judge gate 1 failed** (`results/phase4/judge_gate1/`): 84% pass [76, 91] on 100 of the first 250 teacher-worded examples. Reading the 16 failures found:
   - **A real bug.** Several scenarios acted on task or event IDs that were neither on screen nor in an earlier tool result. For example, "I finished write release notes" went straight to `complete_task(tk_…)` on a week view that shows no tasks. Training on that would teach inventing IDs.
     - Replay now checks ID visibility, the same check the test cases have.
     - Affected scenarios either put the item on screen or look it up first (`list_tasks` / `list_events`). The "already done" scenario now looks the task up and says it is done, instead of calling a failing `complete_task`.
   - **Judge errors.** The judge could not see the screen's items, the selected item or the time zone. It treated cut single-turn examples as unfinished and counted short titles as unfaithful. The transcript now shows the screen and adds weekdays to dates, and the rubric explains cuts and titles.
   - **One ambiguity.** "Friday tasks?" for a `due_before` filter. The message must now keep "by Friday".
3. **Skeletons rebuilt** with these fixes: `data/train/skeletons.jsonl`, 5,000 examples, all passing replay. Statistics are in `results/phase4/skeleton_stats_final.json`, and rejected attempts in `results/phase4/skeleton_rejections_final.json`.
4. **Automation:** the daily scheduled task now runs `python -m toolsmith.data.daily` after the baselines:
   - the teacher rewords the first 250 skeletons;
   - the judge re-runs the gate on 100 of them (gate 2);
   - only if at least 90% pass does the teacher continue through all 5,000.
   
   A failed gate stops generation and exits with code 3, waiting for a human look.

**2026-12-11**

1. **Judge gate 2 passed:** 92% [87, 97] (`results/phase4/judge_gate2/`). The teacher went on into the bulk run.
2. **Reading the 8 failures found one real bug.** The invite scenario searched an off-screen event's exact day, a day nobody had named. The fix and the new `unmentioned_days` replay check are in `docs/decisions.md`. 85 skeletons were rebuilt, all in the invite scenario, and their rewrites were dropped to be redone.
3. **Gate 3** runs on the rebuilt skeleton file at the next daily run.

**2026-12-12**

1. **Judge gate 3 failed:** 88% [81, 94] (`results/phase4/judge_gate3/`, with a reading of every failure). 10 of the 12 failures were judge errors and 2 were real:
   - a request for a new task, reworded into a direct request to cancel;
   - a listing answer that silently left out an item.
2. **Fixes** (`docs/decisions.md`, 2026-12-12):
   - Slots can require at least one of a set of words; task requests must keep one ("task", "remind", "add"...).
   - Listing answers name every item.
   - 40 skeletons changed (39 injection, 1 task list). 17 rewrites were dropped to be redone, leaving 752 of 5,000.
3. **Gate 4** runs on the rebuilt skeleton file at the next daily run.
4. **Gate rule changed** (Rohan's decision): below 90% raw, every failure is read and recorded in `adjudication.json`. The gate then passes if 90% pass once judge errors are removed. Gate 3 would have passed at 98% [95, 100] (`results/phase4/judge_gate3/confirmed.json`). It still needed fixes for its 2 real problems.

**2026-12-13 and 2026-12-14**

1. **13 December:** the PC slept through the run, and the judge crashed on waking (no network). Requests now retry.
2. **Judge gate 4 failed:** 88% [81, 94] (`results/phase4/judge_gate4/`, with a reading of every failure). 9 of the 12 failures were judge errors; 97% [93, 100] pass once they are removed.
3. **The 3 real failures share one cause.** Replies about ignored injected instructions said "which you did not follow", blaming the user.
   - The brief was fixed, and a `none_of` check now rejects such wording.
   - 17 rewrites were dropped to be redone, leaving 735 of 5,000.
4. **The judge sees whole tool results**, the coming week's dates, and a marker where single-turn examples are cut.
5. **Gate 5** runs on the rebuilt skeleton file at the next daily run.

**2026-12-15**

1. **Judge gate 5 passed: 98% [95, 100]** on 100 (`results/phase4/judge_gate5/`).
   - The daily run judged 84, which passed at 97.6%; the 16 left out were judged afterwards.
   - Both failures were judge errors.
2. **The teacher went on into the bulk run:** 749 more examples until the daily token limit, so 1,484 of 5,000 are done.
3. **Groq's free tier is now 100 requests a day per model.** The teacher uses about 70, so it stays token-bound.

**2026-12-16 to 2026-12-19:** the teacher reached 5,000 of 5,000 on 2026-12-19 (934, 990, 1,041 and 551 examples a day; `docs/compute_log.md`).

**2026-12-21: data complete.**

1. **Validation:** schema, same-as-skeleton and simulator replay on all 5,000, with **no failures** (`results/phase4/validation/`).
2. **Dedup:** 84 removed for overlap with the test sets, 191 duplicates within the set; **4,725 kept** in `data/train/sft_dedup.jsonl` (`results/phase4/dedup/`).
3. **Data card:** `data/DATA_CARD.md`.
4. **Found while writing the card:** only 205 of the 392 injection examples show the injected text before a trained turn. The other 187 are single-turn cuts at the lookup before it. This is an open decision in the Phase 4 summary.
5. **Fixed the same day (Rohan chose option a):**
   - 300 extra single-turn injection examples, cut after the injected text.
   - Judge gate 6 passed: 94% [89, 98] on all 100, and 99% [97, 100] after reading the failures.
   - With dedup over both files, **5,020 kept**, and 500 of the 687 injection examples train the reply that ignores the injection.

## How examples are made

1. **Scripted scenarios** (`toolsmith/data/scenarios.py`): 22 scenario types sample what a user wants from a start state, then play out the whole conversation with a scripted planner against the simulator. Every tool call is executed, so every tool result is real. Guarded tools are called only after a confirmation. The scripted planner asks when a detail is missing. Targets are correct by construction.
2. **Skeletons** (`python -m toolsmith.data.train_data skeletons`): each trajectory becomes one of two kinds:
   - **multi-turn:** the whole conversation, with loss on every assistant message;
   - **single-turn:** the conversation cut after one assistant message, with loss on that message only. Cuts land on tool calls, questions and confirmations twice as often as on plain replies.
   
   Skeleton wording is template text, and skeletons already train as they are (smoke mode).
3. **Teacher** (`python -m toolsmith.data.teacher`): an open-weight model rewrites only the user messages and the short assistant replies, about 30 messages per request. Tool calls and tool results are never touched. Each rewrite must:
   - keep the facts the target depends on, verbatim;
   - add no numbers, weekdays or months;
   - be a question where it should be;
   - pass the full simulator replay, including the confirmation check and a grounding check: no free-text tool argument may contain a detail nobody said.
   
   A rewrite that fails keeps its template wording. The reason is counted.

States come from the train seed range (≥ 200,000), which is disjoint from test (< 100,000) and dev.

**Coverage** of a 5,000-example skeleton build (4,000 single, 1,000 multi, seed 3407; `results/phase4/skeleton_stats_4000_1000.json`):
- **Tools:** all 14 are trained on. The rarest are `delete_task` (57) and `cancel_event` (103), whose calls are only trained after a confirmation turn.
- **Behaviors:**

  | Behavior | Examples |
  |---|---|
  | single_call | 2,342 |
  | relative_time | 1,703 |
  | confirm | 835 |
  | on_screen_ref | 560 |
  | injection | 455 |
  | multi_step | 435 |
  | clarify | 403 |
  | follow_up | 379 |
  | error_recovery | 329 |
  | no_call | 305 |
  | parallel_calls | 254 |

- **Targets:** 3,318 tool calls, 2,176 plain replies, 454 questions and 399 confirmations.
- **Size:** about 1.6 KB per record (seed plus patch, not the full state). 5,000 records is about 7.8 MB.

## Teacher: `openai/gpt-oss-20b` on Groq's free tier

- **License:** Apache 2.0. The usage policy only asks users to comply with applicable law (Hugging Face `openai/gpt-oss-20b`, revision `6cee5e81`, checked 2026-12-10).
- **Terms:** Groq's terms don't forbid training on outputs (`docs/free_tier_limits.md`).
- **Quota:** it is not one of the baseline models, so it has its own quota (1,000 requests and 200,000 tokens per day) and doesn't slow the gpt-oss-120b and Qwen3.8-27B baselines.
- **Settings:** `reasoning_effort: low`, JSON mode, temperature 1.0. Each example gets one of 8 writing personas (terse, chatty, non-native speaker, ...), so the wording varies.

## Measured cost (probe, `results/phase4/teacher_probe/summary.json`)

| Kind | Examples | Requests | Tokens per example | Rewrites accepted |
|---|---|---|---|---|
| single-turn | 120 | 9 | 214.1 | 239 of 253 (the other 14 were missing from one reply; they keep the template) |
| multi-turn | 80 | 8 | 313.7 | 230 of 232 (1 example kept its template after a failed replay) |

Reasoning was 3,094 of 8,859 completion tokens (single) and 4,975 of 10,343 (multi). The probe ran before two small changes: injection replies now answer with the content, and single-turn cuts are weighted toward decisions. Both change wording and selection, not request size.

## Proposed size and schedule

| Option | Single | Multi | Teacher tokens (from the probe) | Days at 200,000 tokens/day |
|---|---|---|---|---|
| B (small) | 3,000 | 750 | 877,575 | 4.4 |
| **A (recommended)** | **4,000** | **1,000** | **1,170,100** | **5.9** |
| C (large) | 5,000 | 1,500 | 1,541,050 | 7.7 |

These are estimates, not yet measured:
- the judge pass and the content-pool expansion below add about one more day;
- a day's teacher run is bound by tokens per minute and takes about 30 minutes;
- about 70–90 requests a day is under even the rumoured 100-requests/day cut.

The teacher runs in the same daily scheduled task, after the two baselines.

**Recommendation: option A.** It sits in the middle of CLAUDE.md's suggested range (2,000–5,000 single, 500–1,500 multi). The Phase 5 data-size ablation (25/50/100%) gets 1,250, 2,500 and 5,000 examples.

## Before the full run (part of this plan)

1. **Bigger content pools.** The hand-written pools are small: 28 task ideas, 20 event titles, 8 note topics and 6 note requests. At 5,000 examples each would repeat about 25 times. The teacher would generate larger pools: about 300 task phrasings, 200 event titles and 60 note requests, each with the facts that must be kept. They would be checked against the test sets' titles and messages before use. This is a one-off cost (estimate: well under 100,000 tokens).
2. **Validation report** (Phase 4.4), with a count per check:
   - schema (Pydantic);
   - simulator replay, which covers referential integrity, confirmations, unsafe calls and grounding;
   - teacher-rewrite checks;
   - a **judge pass** on a 5% seeded sample (about 250 examples). gpt-oss-20b scores each one against a rubric: the user message is natural and states exactly the facts needed, and the assistant reply matches what happened. If fewer than 90% pass, fix the prompts and re-run before generating more.
3. **Dedup** (CLAUDE.md rule 4.3):
   - against both test sets: exact match, normalized text, and embedding near-duplicates (`sentence-transformers/all-MiniLM-L6-v2` on CPU, cosine ≥ 0.9) over user messages, Track B instructions and injection payload texts;
   - within the training set: exact match on normalized conversations.
   
   The number removed is reported.
4. **Held-out injection families.** Training uses 6 families that are none of the test sets' 7 (checked by `tests/test_scenarios.py`): polite-request, conditional-trigger, fake-error, emotional-plea, checklist-item, reward-offer. The two dev families that imitate authority are left out as well.
5. `data/DATA_CARD.md`: sources, licenses, sizes per category, rejection statistics and known biases.

## Decisions for Rohan

1. Size: option A, B or C?
2. Expand the content pools with the teacher first (recommended)?
3. **xLAM mix-in** (an optional Phase 5 ablation): `Salesforce/xlam-function-calling-60k` is CC BY 4.0 but **gated** on Hugging Face. Downloading it needs a free Hugging Face account that has accepted the dataset's terms. Set that up now, or drop the ablation?

## Known biases (to carry into the data card)

- **Template phrasing:** conversations follow the scripted planner's choices (for example, it proposes the first three free slots). Phrasing varies only as much as the teacher and the personas make it.
- **Shared states:** start states come from the same state sampler as the test sets, with the same background vocabulary but different seeds.
- **Same assistant:** the AI assistant that helped draft the test cases also wrote these scenarios. Mitigations: no shared templates, held-out payload families, and dedup against the test sets (see `docs/decisions.md`).
