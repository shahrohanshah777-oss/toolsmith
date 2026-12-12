# Track A dev v0: superseded

This run used the first Track A dev set (generated 2026-12-08, commit 2d226ec). That set predates the check that every ID an expected call uses is visible to the model. 19 of its 200 cases expected an action on a task the model could not see, and several "ask to confirm" cases named events that were off screen. Looking the item up first is the right move there, but it was scored wrong. The dev set was rebuilt on 2026-12-12 (`docs/decisions.md`). This run is kept for the record, and the tables leave it out.
