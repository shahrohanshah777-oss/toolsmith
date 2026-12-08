"""Planner demo: calendar, tasks and notes from the simulator, a chat panel, and a trace view.

    python app/planner_app.py --base-url https://api.groq.com/openai/v1 \
        --model openai/gpt-oss-120b --api-key-env GROQ_API_KEY

Any OpenAI-compatible endpoint works: Groq, a vLLM server, or a local llama.cpp server
(`--base-url http://localhost:8080/v1`). The router backend is added in Phase 8. All logic lives in
`toolsmith.demo`; this file only lays out the UI. Needs the `app` extra (gradio).
"""

from __future__ import annotations

import argparse
import json
from collections import defaultdict
from typing import Any

import gradio as gr

from toolsmith.demo import Session
from toolsmith.eval.agents import DecodingConfig, OpenAIAgent
from toolsmith.sim.context import build_context
from toolsmith.sim.models import PlannerState
from toolsmith.sim.sample import sample_state


def calendar_md(state: PlannerState) -> str:
    ctx = build_context(state, view="week")
    days: dict[str, list[str]] = defaultdict(list)
    for item in ctx.visible_items:
        day, _, times = (item.when or "").rpartition(" ")
        days[day].append(f"- `{times}` {item.label} <sub>{item.id}</sub>")
    lines = [f"**Week of {ctx.view_date}** (now {ctx.now:%a %H:%M}, {ctx.timezone})"]
    for day in sorted(days):
        lines += [f"\n**{day}**", *days[day]]
    return "\n".join(lines) if days else lines[0] + "\n\nNo events this week."


def tasks_md(state: PlannerState) -> str:
    rows = [
        f"- [{'x' if t.status == 'completed' else ' '}] {t.title}"
        f"{f' (due {t.due})' if t.due else ''} · {t.priority} <sub>{t.id}</sub>"
        for t in sorted(state.tasks.values(), key=lambda t: (t.status, str(t.due), t.id))
    ]
    return "**Tasks**\n" + ("\n".join(rows) or "None.")


def notes_md(state: PlannerState) -> str:
    rows = [
        f"- **{n.title}**: {n.body[:80]} <sub>{n.id}</sub>"
        for n in sorted(state.notes.values(), key=lambda n: n.created_at, reverse=True)
    ]
    return "**Notes**\n" + ("\n".join(rows) or "None.")


def build_ui(args: argparse.Namespace) -> gr.Blocks:
    def new_session(seed: int) -> Session:
        agent = OpenAIAgent(
            base_url=args.base_url,
            model=args.model,
            api_key_env=args.api_key_env,
            decoding=DecodingConfig(temperature=0.0),
        )
        return Session(sample_state(int(seed)), agent)

    def views(s: Session) -> tuple[Any, ...]:
        state = s.sim.state
        trace = [{"kind": t.kind, **t.data} for t in s.trace]
        return (
            s,
            calendar_md(state),
            tasks_md(state),
            notes_md(state),
            s.chat_history(),
            json.loads(json.dumps(trace)),
            gr.update(value=s.pending_description(), visible=s.awaiting_confirmation),
            gr.update(visible=s.awaiting_confirmation),
            gr.update(visible=s.awaiting_confirmation),
        )

    with gr.Blocks(title="Planner") as demo:
        session = gr.State()
        gr.Markdown(f"# Planner\nModel: `{args.model}` at `{args.base_url}`")
        with gr.Row():
            with gr.Column(scale=1):
                seed = gr.Number(value=args.seed, label="State seed", precision=0)
                reset = gr.Button("New sample state")
                calendar = gr.Markdown()
                tasks = gr.Markdown()
                notes = gr.Markdown()
            with gr.Column(scale=1):
                chat = gr.Chatbot(label="Assistant", height=420)
                box = gr.Textbox(placeholder="e.g. Move my dentist appointment to Friday at 3pm")
                pending = gr.Markdown(visible=False)
                with gr.Row():
                    approve = gr.Button("Confirm", variant="primary", visible=False)
                    reject = gr.Button("Reject", variant="stop", visible=False)
            with gr.Column(scale=1):
                trace = gr.JSON(label="Trace: every tool call and result")

        outputs = [session, calendar, tasks, notes, chat, trace, pending, approve, reject]

        def on_reset(seed_value: float) -> tuple[Any, ...]:
            return views(new_session(int(seed_value)))

        def on_send(s: Session, text: str) -> tuple[Any, ...]:
            if text.strip() and not s.awaiting_confirmation:
                s.send(text)
            return views(s)

        def on_decide(s: Session, ok: bool) -> tuple[Any, ...]:
            if s.awaiting_confirmation:
                s.decide(ok)
            return views(s)

        demo.load(on_reset, [seed], outputs)
        reset.click(on_reset, [seed], outputs)
        box.submit(on_send, [session, box], outputs).then(lambda: "", None, box)
        approve.click(lambda s: on_decide(s, True), [session], outputs)
        reject.click(lambda s: on_decide(s, False), [session], outputs)
    return demo


def main() -> None:
    parser = argparse.ArgumentParser(description="Planner demo")
    parser.add_argument("--base-url", required=True)
    parser.add_argument("--model", required=True)
    parser.add_argument("--api-key-env", default=None, help="env var holding the API key")
    parser.add_argument("--seed", type=int, default=7)
    parser.add_argument("--port", type=int, default=7860)
    args = parser.parse_args()
    build_ui(args).launch(server_port=args.port)


if __name__ == "__main__":
    main()
