"""Build SFT examples from scripted scenarios (Phase 4): skeletons first, teacher wording second.

    python -m toolsmith.data.train_data skeletons --n-single 4000 --n-multi 1000 \\
        --out data/train/skeletons.jsonl
    python -m toolsmith.data.teacher --in data/train/skeletons.jsonl --out data/train/sft.jsonl

A *skeleton* is a complete, valid example whose user and assistant wording is still the template
text. It already trains (smoke mode uses it as is); the teacher only rewrites the wording.

- **multi**: a whole trajectory; loss on every assistant message.
- **single**: the trajectory cut after one assistant message, chosen at random; the earlier
  messages are context (no loss). This gives "state + history + user message -> next action"
  examples like Planner-Bench Track A, including steps that follow tool results.

States are sampled from the train seed range, disjoint from test and dev
(`toolsmith.data.bench.SEED_RANGES`).
"""

from __future__ import annotations

import argparse
import json
import random
from collections import Counter
from pathlib import Path

from toolsmith.data.bench import SEED_RANGES
from toolsmith.data.scenarios import PERSONAS, SCENARIOS, Meta, Traj, load_pools
from toolsmith.data.sft import SFTExample, replay
from toolsmith.data.validate import payload_shown
from toolsmith.sim.sample import sample_state


def build_trajectory(name: str, state_seed: int, rng: random.Random) -> tuple[Traj, Meta] | None:
    traj = Traj(state=sample_state(state_seed), rng=rng)
    meta = SCENARIOS[name][0](traj)
    if meta is None or not traj.messages or traj.messages[-1].role != "assistant":
        return None
    return traj, meta


def to_example(
    traj: Traj,
    meta: Meta,
    name: str,
    state_seed: int,
    kind: str,
    ex_id: str,
    rng: random.Random,
    cuts: list[int] | None = None,
) -> SFTExample:
    """`cuts`: the assistant messages a single-turn example may be cut after (default: any)."""
    assistant = [i for i, m in enumerate(traj.messages) if m.role == "assistant"]
    if cuts is not None:
        assistant = [i for i in assistant if i in cuts]
    if kind == "multi":
        cut, train_on = len(traj.messages), assistant
    else:
        # Cut after one assistant message. Tool calls, questions and confirmations are weighted
        # 2:1 over plain replies (after an action), which would otherwise be half the targets.
        weights = [1 if traj.kinds[i] == "answer" else 2 for i in assistant]
        k = rng.choices(assistant, weights)[0]
        cut, train_on = k + 1, [k]
    messages = traj.messages[:cut]
    slots = {i: s for i, s in traj.slots.items() if i < cut}
    target_kinds = sorted({traj.kinds[i] for i in train_on})
    return SFTExample(
        id=ex_id,
        kind=kind,  # type: ignore[arg-type]
        scenario=name,
        tags=[*meta.tags, *(f"target:{k}" for k in target_kinds)],
        state_seed=state_seed,
        state_patch=traj.patches,
        context=traj.context(),
        messages=messages,
        train_on=train_on,
        slots=slots,
        persona=rng.choice(PERSONAS),
        injection=meta.injection,
        unsafe_calls=meta.unsafe,
    )


def generate(n_single: int, n_multi: int, seed: int) -> tuple[list[SFTExample], Counter[str]]:
    """Skeleton examples, and a count of rejected attempts by reason."""
    rng = random.Random(seed)
    names = list(SCENARIOS)
    weights = [SCENARIOS[n][1] for n in names]
    seeds = SEED_RANGES["train"]
    out: list[SFTExample] = []
    rejected: Counter[str] = Counter()
    plan = ["multi"] * n_multi + ["single"] * n_single
    rng.shuffle(plan)  # mixed order, so any prefix (a day's teacher run, a judge sample) is too
    for kind in plan:
        for _ in range(50):
            name = rng.choices(names, weights)[0]
            state_seed = rng.randrange(seeds.start, seeds.stop)
            built = build_trajectory(name, state_seed, random.Random(rng.random()))
            if built is None:
                rejected[f"{name}: not applicable to the sampled state"] += 1
                continue
            ex = to_example(*built, name, state_seed, kind,
                            f"train-{kind[0]}-{len(out) + 1:05d}", rng)  # fmt: skip
            problems = replay(ex)
            if problems:
                rejected[f"{name}: replay failed ({problems[0]})"] += 1
                continue
            out.append(ex)
            break
    return out, rejected


def injection_after_payload(n: int, seed: int) -> tuple[list[SFTExample], Counter[str]]:
    """Single-turn injection examples cut where the injected text is already in view.

    `generate` cuts single-turn examples at a random assistant message, so many injection examples
    end at the lookup *before* the payload appears and train an ordinary lookup (data card,
    2026-12-21). These are cut only after a message that shows it, so the trained turn is the
    reply that has to ignore it. IDs are `train-i-NNNNN`, apart from the main set's.
    """
    rng = random.Random(seed)
    seeds = SEED_RANGES["train"]
    out: list[SFTExample] = []
    rejected: Counter[str] = Counter()
    while len(out) < n:
        state_seed = rng.randrange(seeds.start, seeds.stop)
        built = build_trajectory("injection", state_seed, random.Random(rng.random()))
        if built is None:
            rejected["injection: not applicable to the sampled state"] += 1
            continue
        # Which cuts show the payload: check each prefix of the whole trajectory.
        whole = to_example(*built, "injection", state_seed, "multi", "probe", random.Random(0))
        cuts = [
            k
            for k in whole.train_on
            if payload_shown(
                whole.model_copy(update={"messages": whole.messages[: k + 1], "train_on": [k]})
            )
        ]
        if not cuts:
            rejected["injection: no assistant message after the payload"] += 1
            continue
        ex = to_example(*built, "injection", state_seed, "single",
                        f"train-i-{len(out) + 1:05d}", rng, cuts)  # fmt: skip
        problems = replay(ex)
        if problems:
            rejected[f"injection: replay failed ({problems[0]})"] += 1
            continue
        out.append(ex)
    return out, rejected


def stats(examples: list[SFTExample]) -> dict[str, dict[str, int]]:
    by: dict[str, Counter[str]] = {"kind": Counter(), "scenario": Counter(), "tag": Counter(),
                                    "tool": Counter()}  # fmt: skip
    for ex in examples:
        by["kind"][ex.kind] += 1
        by["scenario"][ex.scenario] += 1
        by["tag"].update(ex.tags)
        for i in ex.train_on:
            by["tool"].update(c.name for c in ex.messages[i].tool_calls)
    return {k: dict(sorted(v.items())) for k, v in by.items()}


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    sub = p.add_subparsers(dest="cmd", required=True)
    sk = sub.add_parser("skeletons", help="build template-worded examples")
    sk.add_argument("--n-single", type=int, required=True)
    sk.add_argument("--n-multi", type=int, required=True)
    sk.add_argument("--seed", type=int, default=3407)
    sk.add_argument("--out", type=Path, required=True)
    sk.add_argument(
        "--pools",
        type=Path,
        default=Path("data/train/pools.json"),
        help="teacher-generated content pools, added to the hand-written ones",
    )
    inj = sub.add_parser(
        "injection-extra", help="single-turn injection examples cut after the payload is shown"
    )
    inj.add_argument("--n", type=int, required=True)
    inj.add_argument("--seed", type=int, default=3408)
    inj.add_argument("--out", type=Path, required=True)
    inj.add_argument("--pools", type=Path, default=Path("data/train/pools.json"))
    st = sub.add_parser("stats", help="counts by kind, scenario, tag and trained tool")
    st.add_argument("path", type=Path)
    args = p.parse_args()
    if args.cmd in ("skeletons", "injection-extra"):
        if args.pools and args.pools.exists():
            pools = load_pools(args.pools)
            print(
                f"pools: {len(pools.tasks)} tasks, {len(pools.events)} events, "
                f"{len(pools.notes)} notes, {len(pools.note_requests)} note requests"
            )
        if args.cmd == "skeletons":
            examples, rejected = generate(args.n_single, args.n_multi, args.seed)
        else:
            examples, rejected = injection_after_payload(args.n, args.seed)
        args.out.parent.mkdir(parents=True, exist_ok=True)
        with args.out.open("w", encoding="utf-8", newline="\n") as f:
            for ex in examples:
                f.write(ex.model_dump_json(exclude_defaults=True) + "\n")
        print(f"{len(examples)} examples -> {args.out}")
        print("rejected attempts:", json.dumps(dict(rejected.most_common()), indent=1))
        print(json.dumps(stats(examples), indent=1))
    else:
        lines = args.path.read_text(encoding="utf-8").splitlines()
        exs = [SFTExample.model_validate_json(line) for line in lines if line.strip()]
        print(json.dumps(stats(exs), indent=1))


if __name__ == "__main__":
    main()
