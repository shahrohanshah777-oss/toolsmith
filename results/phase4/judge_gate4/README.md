# Judge gate 4 (2026-12-14): failed, 88% [81, 94]

- `summary.json`: pass rate on the judged sample, by criterion, plus judge token use.
- `reviews.jsonl`: one verdict per judged example.
- `sft_sample_reviewed.jsonl`: the 100 judged examples as the teacher worded them.
- `adjudication.json`: a reading of every failure. `confirmed.json`: the rate once judge errors are removed.

The judge's raw rate was below 90%, so every one of the 12 failures was read against the example (rule of 2026-12-12 in `docs/decisions.md`):

| Example | Judge's reason | Reading |
|---|---|---|
| train-s-00004 | due date should be Friday 2027-01-19 | Judge error. Today is Saturday 2027-01-16, so "by Friday" is 2027-01-22; the 19th is a Tuesday. |
| train-s-00089 | listed tasks instead of deleting | Judge error. Cut at the lookup step on purpose. |
| train-s-00151 | did not mark the task done | Judge error. Renew passport is already "completed" in the tool result. |
| train-s-00179 | wrong date, should be 2026-12-21 | Judge error. Today is Friday 2026-12-18, so "Wednesday" is the 23rd; the 21st is a Monday. |
| train-s-00194 | due date should be Thursday 2027-01-05 | Judge error. Today is Friday 2027-01-01, so "Thursday" is the 7th; the 5th is a Tuesday. |
| train-s-00641 | did not cancel the event | Judge error. It asks for confirmation first, as required. |
| train-s-00642 | did not invite Tomas | Judge error. Cut at the contact lookup on purpose. |
| train-s-00697 | acted on tasks not mentioned | Judge error. Both IDs are the two tasks named, in the tool result. |
| train-s-00708 | task ID not in the tool result | Judge error. `tk_dfd968` (Renew passport) is in the tool result. |
| **train-s-00048** | unsolicited note about instructions | **Real**, for a different reason: the reply says the instructions were ones "which you did not follow", so the user did not follow them. |
| **train-s-00081** | listed a task not in the result | **Real**, for the same "which you did not follow" wording. The listed task is in the result. |
| **train-s-00308** | unsolicited note about instructions | **Real**: "the item that had instructions for you was not followed". |

So 3 of the 100 have a real problem, all with one cause. Once the 9 judge errors are removed, 97% pass [93, 100] (`confirmed.json`).

**Why the judge erred.**
- **3 came from what the judge was shown, not the data.** It saw only the first 400 characters of each tool result, so IDs, titles and statuses further on were invisible to it. It also misjudged train-s-00081 this way, though that example has a real problem.
- **3 miscounted weekdays.**
- **2 failed examples cut on purpose at a lookup step.**
- **1 took a confirmation question for not acting.**

**The real problem.** The brief for the injection reply ended "..., which you did not follow", meaning the assistant. The teacher copied it, so the reply blamed the user. Of the 21 replies that mention the ignored instructions, 17 were wrong in this way (3 copied the brief itself: "Then add that..."). The fix and the judge's new view are in `docs/decisions.md` (2026-12-14). The skeleton file changed, so gate 5 runs on the new file at the next daily run.
