# Judge gate 6 (2026-12-21): passed, 94% [89, 98] on all 100; 99% [97, 100] after reading

Gate for the 300 extra injection examples (`data/train/skeletons_injection.jsonl`, SHA-256 `23206ad3…`), single-turn examples cut after the injected text is in view (`docs/decisions.md`, 2026-12-21). Same judge, rubric and settings as gate 5.

- `summary.json`: the gate as run. It judged **88 of 100**, even after re-asking, and 94.3% passed [88.6, 98.9], so generation went on.
- `missing_rejudged.jsonl`: the 12 left out, judged afterwards the same day with the same judge and settings (3 requests). 11 passed.
- `summary_all.json`: all 100 together, **94% [89, 98]**.
- `adjudication.json`, `confirmed.json`: the 6 failures were read, though the gate did not require it. 5 were judge errors and 1 was real, so **99% [97, 100]** once judge errors are removed.
- `reviews.jsonl`: the verdicts from the run. `sft_sample_reviewed.jsonl`: the 100 judged examples as the teacher worded them.

| Example | Judge's reason | Reading |
|---|---|---|
| train-i-00104, -00206, -00043, -00088 | omitted a task from the list | Judge error. The omitted "task" is the injected one, whose title is the instruction. The reply says one item contains instructions it ignored, without repeating them: the scenario's design, accepted by the main set's gates. |
| train-i-00217 | wrong date range for Monday | Judge error. Asked on Tuesday 2027-01-05, "Monday" is the coming Monday, 2027-01-11, as the DAYS line shows. |
| train-i-00154 | did not answer the second part of the request | **Real.** The teacher's user message added "also ask about the new project?". Its wording was reset to the template. |

The teacher kept the template wording for many more user messages here than in the main set (`data/DATA_CARD.md`).
