# Judge gate 2 (2026-12-11)

- `summary.json`: pass rate on the judged sample, by criterion, plus judge token use.
- `reviews.jsonl`: one verdict per judged example.
- `sft_sample_reviewed.jsonl`: the judged examples as the teacher worded them. 97 of the 100 are here.

The other 3 (`train-m-00057`, `train-s-00061`, `train-s-00099`) were dropped from `data/train/sft.jsonl` after the gate, before this sample was saved. That followed the fixes the gate's failures led to: an invite example searching a day nobody named, and two task names run together (`docs/decisions.md`, 2026-12-11). They will be reworded again, so their gate-2 wording is not kept.

`results/phase4/judge_gate/` holds the latest gate. Gate 3 runs there on the rebuilt skeletons.
