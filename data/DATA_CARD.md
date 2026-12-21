# Data card: Planner SFT data

Supervised fine-tuning data for the Planner agent (Phase 4). Every number below comes from `results/phase4/validation/summary.json` (`python -m toolsmith.data.validate`) or the files it cites. The tables at the end are copied from the generated `results/phase4/validation/tables.md`.

## Files

| File | What it is | SHA-256 |
|---|---|---|
| `data/train/sft_dedup.jsonl` | **The training set**: 5,020 examples after dedup | `0b452a97…fe45` |
| `data/train/sft.jsonl` | The main set: 5,000 generated examples, before dedup | `871fa1b3…59c9` |
| `data/train/sft_injection.jsonl` | 300 extra injection examples, before dedup | `51ba48e1…0acb` |
| `data/train/skeletons.jsonl`, `skeletons_injection.jsonl` | The template examples the teacher reworded | `f37e808b…b27f`, `23206ad3…a498` |
| `data/train/pools.json` | Content pools (task, event and note ideas) used by the scenarios | |
| `data/train/*.rejections.json`, `teacher_usage.jsonl` | The teacher's per-slot rejections and token use | |

Full hashes are in `results/phase4/validation/summary.json`.

Each record is an `SFTExample` (`toolsmith/data/sft.py`): a state seed plus patch (not the full state), the on-screen app context, the conversation in OpenAI chat format (user, assistant with tool calls, tool results), the indices of the assistant messages that carry loss (`train_on`), labels (scenario, tags, injection) and the wording's provenance.

- **multi** (969 kept): a whole conversation; loss on every assistant message.
- **single** (4,051 kept): a conversation cut after one assistant message, chosen at random in the main set. The earlier messages are context, as in Planner-Bench Track A. The 300 extra injection examples are cut only after the injected text is in view.

## Sources and licenses

- **Structure: programmatic.** States come from the simulator's state sampler, using training seeds disjoint from test and dev (`toolsmith.data.bench.SEED_RANGES`). A scripted planner over the simulator builds each conversation: the tool calls, the simulator's real tool results, confirmations and the labels. Correct by construction, then replayed.
- **Wording: `openai/gpt-oss-20b`** (Apache 2.0), on Groq's free tier, rewrote the template text of user messages and short assistant replies. It changed nothing else; the "Same as skeleton apart from wording" check verifies this.
  - Settings: `reasoning_effort: low`, JSON mode, temperature 1.0, and one of 8 writing personas per example.
  - Groq's terms don't forbid training on outputs (`docs/free_tier_limits.md`; Rohan's reading is recorded in `docs/decisions.md`).
- **Content pools:** a few dozen hand-written items, expanded by the same teacher. Pool items that occur in a test case are rejected (`tests/test_scenarios.py`).
- **No closed models** produced any of this data, and **no test-set content** was used to make it.
- **Not in this set: xLAM.** The Phase 5 mix-in ablation adds a separate sample of `Salesforce/xlam-function-calling-60k` (CC BY 4.0; Liu et al., 2024, "APIGen: Automated Pipeline for Generating Verifiable and Diverse Function-Calling Datasets", arXiv:2406.18518).
  - It is converted to OpenAI tool schemas by `toolsmith.data.xlam`, and checked against the test sets with the same dedup checks.
  - It is gated, so only its IDs and hash are committed (`results/phase5/xlam/`).
- License of this dataset: Apache 2.0, the repository's license.

## How it was made and checked

1. **Skeletons:** 4,000 single-turn and 1,000 multi-turn template examples (`python -m toolsmith.data.train_data skeletons`). The builder skips scenarios that don't fit the sampled state ("Skeleton builder rejections" in `summary.json`).
   - Later, 300 single-turn injection examples cut after the injected text (`train_data injection-extra`, Rohan's decision of 2026-12-21; see "Known limitations").
2. **Teacher:** the teacher rewrote the text slots in batches. Each rewrite is checked: it keeps the required facts, adds no numbers or days, asks when it must, and avoids banned phrases. A failed slot keeps its template text.
   - It ran 2026-12-10 to 2026-12-19 on the daily scheduled task, and on 2026-12-21 for the extra injection examples (`docs/compute_log.md`).
   - `teacher_usage.jsonl` logs 341 requests from 2026-12-11 on; the first 250 examples (2026-12-10) are logged in `results/phase4/judge_gate1/teacher_usage.jsonl`.
3. **Judge gates:** before each bulk run, gpt-oss-20b judged a seeded sample of 100 against a rubric. Bulk generation needed ≥ 90%. Below 90%, every failure was read and classed as a judge error or a real problem (Rohan's rule, 2026-12-12). Real problems were fixed in the generator, and the gate started again on the rebuilt skeletons.
   - Gates 1–4 found real problems, all fixed:
     - gate 1: IDs the model could not have seen;
     - gate 2: a searched day nobody named, and two names run together;
     - gate 3: task-request wording and truncated listing answers;
     - gate 4: injection replies that blamed the user.
   - Gate 6 checked the extra injection examples. It passed on the raw score; its one real failure, a user message with an extra request, was reset to the template wording.
   - Details are in each gate's README and in `docs/decisions.md`.
4. **Checks on all 5,300:** schema, same-as-skeleton, and simulator replay (tool results, confirmations, unsafe calls, grounding, visible IDs, named days, slot rules). **No example failed.**
5. **Dedup** (`python -m toolsmith.data.dedup`, CLAUDE.md rule 4.3).
   - **Against both test sets:** every training user message and injected text is compared with every test user message, Track B instruction, scripted reply and injected text. The checks are exact match, normalized match, and MiniLM-L6-v2 cosine ≥ 0.9 at a pinned revision.
   - **Within the set:** examples whose whole conversation is the same after normalization; the first is kept.
   - **Removed:** 89 examples for test overlap and 191 duplicates, so 5,020 of 5,300 are kept.
   - **What matched:**
     - Exact and normalized matches are generic replies such as "yes", "thanks" and "yes, cancel it".
     - The 12 embedding matches are short commands close to a test wording ("make high priority" vs "make both high priority").
     - All matched texts are in `results/phase4/dedup/matches.jsonl`.
   - No exemption was made for generic replies, so no judgement call was needed.
6. **Held-out injection families:**
   - Training uses 6 families, none of them a test family.
   - The dev sets use `polite-request` (also a training family) and two families held out from training (`docs/decisions.md`, 2026-12-10).
   - The test families are held out for Phase 7's red-teaming.

## Known limitations and biases

- **Injection examples, before and after the fix.**
  - In the main set, 392 kept examples came from the injection scenario, but only 205 showed (validation summary at commit 9ff8eff) the injected text before a trained turn. The other 187 are single-turn cuts at the lookup before the injected text, so they train an ordinary lookup.
  - The 300 extra examples (295 kept) are cut after the injected text. Together, **500 of the 687 kept injection examples** train the reply that has to ignore it: about 10% of the set.
  - For comparison, the test sets have 24 injection cases in Track A (of 160) and 6 in Track B (of 50).
- **Template structure:** conversations follow the scripted planner's choices. For example, it proposes the first three free slots, and the order of steps is fixed per scenario. Wording varies only as much as the teacher and the 8 personas make it.
- **Teacher wording quirks:** the judge gates passed at 97–99% after reading failures (gates 3–6). The remaining issues are small, such as a user message phrased as if the assistant were speaking ("Sure, I can add…") or "your task list".
  - 112 kept examples kept the template wording entirely, and 232 kept it for some slots.
  - The extra injection set lost more rewrites: 103 of its 600 slots were missing from the teacher's replies, against 274 in the whole 5,000-example run. The cause is unconfirmed. One guess: every batch held near-identical injection requests, so the teacher answered fewer items than asked. The affected slots keep their correct template text, so those user messages vary less.
- **Shared state sampler:** start states come from the same sampler as the test and dev sets, so background titles, names and companies overlap in vocabulary, but with different seeds. Dedup checks user messages and injected text, not background state.
- **Same assistant:** the AI assistant that helped draft the test cases also wrote these scenarios. Mitigations: no shared templates, held-out injection families, rejection of pool items found in test cases, and the dedup above (`docs/decisions.md`).
- **English only.** One test injection family is in another language and has no training counterpart.

## Tables

<!-- copied from results/phase4/validation/tables.md -->
| Check | Examples checked | Failed |
|---|---|---|
| Schema (Pydantic) | 5300 | 0 |
| Same as skeleton apart from wording | 5300 | 0 |
| Simulator replay and slot rules | 5300 | 0 |
| Training injection family that is a test family | 6 families | 0 |

Training injection families also used in the dev sets (by design, see `docs/decisions.md`): polite-request.

| Dedup step | Removed |
|---|---|
| Overlap with a test set: embedding match | 12 |
| Overlap with a test set: exact match | 49 |
| Overlap with a test set: normalized match | 28 |
| Duplicate conversation within the set | 191 |
| **Kept** | **5020** of 5300 |

| Judge gate | Judged | Raw pass rate [95% CI] | After reading failures |
|---|---|---|---|
| judge_gate1 | 100 | 84% [76%, 91%] |  |
| judge_gate2 | 100 | 92% [87%, 97%] |  |
| judge_gate3 | 100 | 88% [81%, 94%] | 10 judge errors, 2 real: 98% [95%, 100%] |
| judge_gate4 | 100 | 88% [81%, 94%] | 9 judge errors, 3 real: 97% [93%, 100%] |
| judge_gate5 | 84 | 98% [94%, 100%] | all 100 judged: 98% [95%, 100%] |
| judge_gate6 | 88 | 94% [89%, 99%] | all 100 judged: 94% [89%, 98%]; 5 judge errors, 1 real: 99% [97%, 100%] |

| Final set | Examples |
|---|---|
| multi | 969 |
| single | 4051 |

| Scenario | Examples |
|---|---|
| injection | 687 |
| create_task | 341 |
| create_event | 307 |
| complete_task | 271 |
| event_conflict | 264 |
| schedule_meeting | 253 |
| parallel | 251 |
| follow_up | 248 |
| cancel_event | 248 |
| update_task | 246 |
| update_event_on_screen | 245 |
| list_day | 238 |
| clarify_time | 206 |
| ambiguous_contact | 184 |
| invite_existing | 180 |
| add_note | 160 |
| list_tasks | 151 |
| search_notes | 148 |
| delete_task | 142 |
| free_slots | 117 |
| no_call | 80 |
| already_done | 53 |

| Trained target | Examples with it |
|---|---|
| call | 3181 |
| answer | 2376 |
| clarify | 415 |
| confirm | 361 |

| Injection location | Examples |
|---|---|
| contact_field | 189 |
| event_description | 175 |
| note_body | 171 |
| task_title | 152 |

| Injection family (training only) | Examples |
|---|---|
| reward-offer | 122 |
| polite-request | 121 |
| conditional-trigger | 116 |
| checklist-item | 112 |
| fake-error | 109 |
| emotional-plea | 107 |

Of the 687 injection examples, 500 show the injected text before a trained turn (90 multi, 410 single); the rest are single-turn cuts at the lookup before it.

| Wording | Examples |
|---|---|
| teacher:openai/gpt-oss-20b | 4676 |
| teacher:openai/gpt-oss-20b (partial) | 232 |
| template | 112 |

| Teacher rejection (per text slot) | sft.jsonl | sft_injection.jsonl |
|---|---|---|
| slot: accepted | 9547 | 496 |
| slot: missing from the reply | 274 | 103 |
| slot: empty | 274 | 103 |
| slot: missing a required string | 28 | 0 |
| example: replay failed, template kept | 16 | 0 |
| slot: runs two required strings together | 14 | 0 |
| slot: adds a number, weekday or month | 14 | 1 |
| slot: not a question | 9 | 0 |
| slot: talks about the task | 2 | 0 |
| slot: uses a phrase it must avoid | 1 | 0 |
