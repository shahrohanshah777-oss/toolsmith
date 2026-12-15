# Judge gate 5 (2026-12-15): passed, 98% [95, 100]

The first gate with the judge's new view (whole tool results, a DAYS line, a cut marker; `docs/decisions.md`, 2026-12-14).

- `summary.json`: the gate as the daily run scored it. It judged only **84 of 100**: 4 of the 20 judge replies reviewed 1 of their 5 examples. On those 84, 97.6% passed [94.0, 100], and generation went on.
- `missing_rejudged.jsonl`: the 16 left out, judged afterwards the same evening with the same judge, prompt and settings (4 requests). All 16 passed.
- `summary_all.json`: all 100 together, **98% [95, 100]**.
- `reviews.jsonl`: the verdicts from the daily run. `sft_sample_reviewed.jsonl`: the 100 judged examples as the teacher worded them.

The judge now asks once more for any examples a reply leaves out (`toolsmith.data.judge.judge`).

The 2 failures were read, though the gate did not require it:

| Example | Judge's reason | Reading |
|---|---|---|
| train-s-00092 | only listed tasks, did not mark done | Judge error. Cut at the lookup step on purpose. |
| train-s-00527 | wrong Tuesday | Judge error. Asked on Wednesday 2026-12-09, "on Tuesday" is the coming Tuesday, 2026-12-15, as the DAYS line and the rubric say. (Last Tuesday's event is on screen, so the question is mildly ambiguous. The generator resolves a bare weekday to the coming one.) |
