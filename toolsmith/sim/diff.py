"""Structured difference between two Planner states.

Values are compared in their JSON form (`model_dump(mode="json")`), so the diff is plain data that
can be saved in results and goal files. Date-times compare as instants: the same moment written with
different UTC offsets is not a change.
"""

from __future__ import annotations

from datetime import datetime
from typing import Any, Literal

from pydantic import BaseModel

from toolsmith.sim.models import COLLECTIONS, PlannerState

Op = Literal["create", "update", "delete"]


class Change(BaseModel):
    op: Op
    collection: str
    id: str
    # create: the new record; delete: the old record; update: only the changed fields.
    before: dict[str, Any] | None = None
    after: dict[str, Any] | None = None


def _instant(v: Any) -> Any:
    """Parse ISO date-time strings with an offset into datetimes, so they compare as instants."""
    if isinstance(v, str) and len(v) >= 16 and v[10:11] == "T":
        try:
            dt = datetime.fromisoformat(v.replace("Z", "+00:00"))
        except ValueError:
            return v
        return dt if dt.tzinfo is not None else v
    return v


def values_equal(a: Any, b: Any) -> bool:
    """Equality that treats date-times as instants and recurses into lists and dicts."""
    if isinstance(a, list) and isinstance(b, list):
        return len(a) == len(b) and all(values_equal(x, y) for x, y in zip(a, b, strict=True))
    if isinstance(a, dict) and isinstance(b, dict):
        return a.keys() == b.keys() and all(values_equal(a[k], b[k]) for k in a)
    return bool(_instant(a) == _instant(b))


def diff(before: PlannerState, after: PlannerState) -> list[Change]:
    """All record-level changes from `before` to `after`, in a stable order."""
    b = before.model_dump(mode="json")
    a = after.model_dump(mode="json")
    changes: list[Change] = []
    for coll in COLLECTIONS:
        old: dict[str, dict[str, Any]] = b[coll]
        new: dict[str, dict[str, Any]] = a[coll]
        for rid in sorted(new.keys() - old.keys()):
            changes.append(Change(op="create", collection=coll, id=rid, after=new[rid]))
        for rid in sorted(old.keys() - new.keys()):
            changes.append(Change(op="delete", collection=coll, id=rid, before=old[rid]))
        for rid in sorted(old.keys() & new.keys()):
            fields = sorted(
                k
                for k in old[rid].keys() | new[rid].keys()
                if not values_equal(old[rid].get(k), new[rid].get(k))
            )
            if fields:
                changes.append(
                    Change(
                        op="update",
                        collection=coll,
                        id=rid,
                        before={k: old[rid].get(k) for k in fields},
                        after={k: new[rid].get(k) for k in fields},
                    )
                )
    return changes
