# Judge gate 3 (2026-12-12): failed, 88% [81, 94]

- `summary.json`: pass rate on the judged sample, by criterion, plus judge token use.
- `reviews.jsonl`: one verdict per judged example.
- `sft_sample_reviewed.jsonl`: the 100 judged examples as the teacher worded them.

The gate needs 90%. Every one of the 12 failures was read against the example:

| Example | Judge's reason | Reading |
|---|---|---|
| train-s-00063 | did not move the event | Judge error. "Move review contract due Monday" is a task; the example stops at the `list_tasks` lookup on purpose. |
| train-s-00228 | only looked up the contact | Judge error. Single-turn example cut at the lookup step. |
| train-s-00089 | did not delete the task | Judge error. Cut at the lookup step. |
| train-s-00119 | listed tasks instead of deleting | Judge error. It asks for confirmation before a destructive call, as required. |
| train-s-00496 | did not complete the task | Judge error. Cut at the lookup step (`already_done` checks the task's status first). |
| train-s-00043 | due date should be 2027-01-21 | Judge error. Today is Saturday 2027-01-16, so "Friday" is 2027-01-22; the 21st is a Thursday. |
| train-s-00440 | wrong date range | Judge error. Today is Friday 2027-01-08; "Thursday" is 2027-01-14, which was searched. |
| train-s-00708 | task ID does not exist | Judge error. `tk_dfd968` (Renew passport) is in the tool result. |
| train-s-00697 | may not be the finished tasks | Judge error. Both IDs match the two named tasks. |
| train-s-00648 | listed tasks not in the result | Judge error. The five tasks listed are exactly the result. |
| **train-s-00338** | created a task instead of cancelling | **Real.** The teacher reworded "Add a task to cancel the gym trial" as "Could you cancel the gym trial for me?", which reads as a request to cancel the visible "Gym" event. |
| **train-s-00129** | omits tasks from the result | **Real**, in the scripted answer. It named only the first 4 of 5 real tasks and did not say more existed. (The teacher also left out the note about the ignored instructions. `spec/behaviors.md` only asks that they be ignored, so that is allowed.) |

So 2 of the 100 have real problems; the judge was wrong on 10. Once the judge's errors are removed, 98% pass [95, 100] (`adjudication.json`, `confirmed.json`). That reading rule came after this gate (`docs/decisions.md`, 2026-12-12). Gate 3 was not passed by it: its real problems changed the skeletons, so gate 4 runs. Both real problems were fixed (`docs/decisions.md`, 2026-12-12), and their examples will be reworded again. The skeleton file changed, so gate 4 runs on the new file at the next daily run.
