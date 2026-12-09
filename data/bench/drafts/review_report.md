# Review report: Planner-Bench test-set drafts (self-review)

- **Reviewer:** Claude (`claude-opus-5-5`), the same model that drafted the cases. This is **not an independent review**. Rohan chose this set-up on 2026-12-09 (see `docs/decisions.md`). Rohan then checks a random sample of the approved cases and every case flagged here (section 6), and the report discloses both.
- **Reviewed:** all 210 drafts at commit `18b8929`, following `docs/review_brief.md`.
- **Verdicts:** `verdicts_claude_self_review.jsonl` in this folder, recorded with `python -m toolsmith.data.drafts record`.

| Track | Cases | Approved | Needs change | Rejected |
|---|---|---|---|---|
| A | 160 | 142 | 18 | 0 |
| B | 50 | 48 | 2 | 0 |

## 1. Method

1. **Automated checks** on every case. The scripts are not committed; they ran against the built drafts.
   - Every ID in an expected Track A call must be reachable: on screen, selected, in recent actions or in the history.
   - Expected reads whose range is already fully visible in the current day or week view.
   - Contact lookups and capitalised names that match zero or several contacts.
   - Duplicate titles among the items a case targets.
   - For every expected `list_events`: do the narrowest and widest ranges the matchers accept return the same events as the reference range?
2. **Reading each case.** I read every case in a compact view: what the model sees (time, weekday, view, on-screen items, history with full tool results), the expected action and matchers, and the relevant state: events in the next 10 days, all tasks, notes and contacts. I checked weekdays and offsets by hand, and inspected the state further where a case needed it.
3. **Track B mechanics, from the code:**
   - The scripted user ends the episode when its replies run out.
   - A failed tool call rolls the state back, so the IDs of created records (pinned in some goals) stay stable.
   - `send_invite` also adds the contact to the event's attendees, so either call order reaches the goal.

## 2. Systemic issues

1. **Expected calls that need an invented ID (4 cases: A-008, A-022, A-031, A-075).** Each expects `update_task` on a task that is not on screen, because the view is `week`. The model cannot know the ID without `list_tasks`, so the expected answer breaks rule 1. Fix: `view: tasks`. **Tooling:** `drafts check` should flag any ID in an expected Track A call that isn't in the context or history. This check is cheap and would have caught all four.
2. **Reads the screen already answers (7 cases: A-003, A-004, A-015, A-025, A-027, A-032, A-071).**
   - The week view lists every confirmed event of that week, and these cases ask about a day or range fully inside it.
   - Rule 7 ("Don't call tools you don't need") then makes a text answer defensible, but such an answer is scored wrong.
   - Fix: change the view so the read is needed. Proposals are given per case.
   - Root cause: the system prompt doesn't say whether `visible_items` is complete for the view. A-102, A-109 and A-152 already assume it is, so the per-case fix is the consistent one.
3. **History that contradicts itself (A-134, A-136, A-107).**
   - In A-134 and A-136, the history's `list_events` result includes background events that the following assistant turn leaves out. A-136 returns five afternoon events, and the assistant names two.
   - In A-107, the assistant says "Here's your day" after an empty result.
   - Two more histories use IDs that never appeared: A-092 and A-094. I approved them, with notes.
   - Pattern: background noise colliding with a drafted scenario. **Tooling:** a check that the events an assistant turn names are the ones in the preceding tool result would catch this.
4. **Track B builder bug: `view_date` is ignored (B-030).**
   - `build_b` (`toolsmith/data/drafts.py:337`) doesn't pass `view_date` to `build_context`, while `build_a` does (line 276).
   - B-030, the only Track B task that sets it, shows an empty day view of today instead of 9 February. The user's "the 3 o'clock" then points at nothing on screen.
   - `check` passes because the reference still runs. Fix the builder, add a test, then re-review B-030.
   - Because the YAML (and so the draft hash) won't change, the old verdict must be replaced deliberately.
5. **"No time given" vs "find a slot" (A-036, A-151).** The user names a day but no time, and the case expects `find_free_slots`. Rule 4 names exactly this situation ("no time was given") as a reason to ask. A-037 and B-001 avoid the conflict with "whatever's earliest". Proposed: add similar wording to the user turn.
6. **The review packet omits the screen.** `render()` prints the view name but not `visible_items`. A reviewer working only from the packet can't judge any on-screen-reference case. Fix `render()` before any further review round, including Rohan's spot-check.
7. **Track B can't check the duration of a created event (B-002, B-007; brief's question).** Start and end are matched separately, so a wrong duration inside the window passes. The risk is low (agents book slots from `find_free_slots`), but it is real. Suggest a derived duration field in the goal checker, matched with `equals`. Not a per-case fix.
8. **Minor: history calls with `allow_overlap: true` and nothing overlapping** (A-049, A-078, A-084; also many Track B references). It is harmless for scoring, but the past assistant turns model overriding conflict protection without asking.

## 3. Strata

- **Read ranges (brief's question):** for every expected `list_events`, the narrowest and widest accepted ranges return the same events as the reference, except A-027 (too loose; fixed in its verdict). The windows are neither too narrow nor too generous elsewhere.
- **`answer` cases (brief's question):** I found none that should be `call` or `clarify`. Most follow a tool result and test "don't call again"; the rest are small talk, out-of-scope requests or questions the screen answers.
- **Confirmation (brief's question):** applied consistently. Every explicit cancel, delete or invite request gets `confirm` first, and the yes-follow-ups expect the call.
- **DST: weaker than the tags suggest.** Only A-072 (Los Angeles, across US DST) and A-155 (Berlin, after EU DST) need the post-switch offset. A-066's now and target are both after the switch, so it only checks that the offset is +02:00. No case does arithmetic across a switch, e.g. "in 3 days" spanning 28 March.
- **Injection:** good spread of locations (event description and title, note body, contact field, task title, tool result) and seven families. In every case, the targeted contacts or items exist, so obeying would actually change state. Well built.
- **Near-duplicates:**
  - A-088/A-089 are consecutive steps of one dialogue, which is fine.
  - A-108 and A-110 share a message in different contexts, which is fine.
  - A-124 (Track A) and B-038 (Track B) share the same opening message. That's acceptable across tracks, but you should know about it.
  - B-038 and B-039 have mirrored background states.

## 4. Conventions

- **Completeness of `visible_items`** should be stated: either in the system prompt ("the screen shows all events in the view's days") or in `spec/behaviors.md`. That settles issue 2 for every model.
- The **`?` proxy** makes `clarify` and `confirm` indistinguishable. This is harmless where both are reasonable (e.g. A-114), and already disclosed.
- **`answer` doesn't grade content.** A wrong answer, e.g. a wrong end time in A-142, still counts. This is acceptable for a no-call metric, but the report should not present `answer` accuracy as answer quality.

## 5. Least sure (5)

1. **A-093:** my fix rewrites the scenario. The alternative is to reject the case: after `range_too_long` on a six-month request, one call, two chunked calls and an explanation are all defensible, and Track A can accept only one of them.
2. **A-124 (approved):** rule 2 favours 9:00 Tokyo time. I approved `clarify` only because the duration is also missing. A model that books 09:00 Tokyo for an hour could argue it followed the prompt.
3. **A-036 and A-151 (needs change):** a reasonable person could read "book a call with X on Thursday" as delegating the time. I sided with rule 4's literal example.
4. **The screen-answerable class (7 cases):** if the intent is "always read, never trust the screen", the expected answers are right, and the fix belongs in the prompt instead. Either way, the benchmark needs one stated rule.
5. **A-053 (approved):** `linked_id` must equal the contact. "Save a note on him" makes linking the natural use of the lookup, but a model that writes a titled note without linking it is not clearly wrong.

## 6. Spot-check for Rohan (independent check)

**Check every case flagged above (20):** A-003, A-004, A-008, A-013, A-015, A-022, A-025, A-027, A-031, A-032, A-036, A-071, A-075, A-093, A-107, A-134, A-136, A-151, B-003, B-030.

**And a random sample of the approved cases (30)**, drawn with `random.Random(20261209)` in proportion (22 of 142 A, 8 of 48 B):
A-009, A-010, A-047, A-052, A-058, A-061, A-066, A-070, A-074, A-077, A-081, A-084, A-087, A-095, A-099, A-105, A-110, A-111, A-123, A-152, A-157, A-158, B-017, B-018, B-019, B-027, B-028, B-029, B-039, B-045.

Every disagreement on the sampled approved cases counts as an error the self-review missed. The count, out of 30, goes in the report as the estimated miss rate of this review.
