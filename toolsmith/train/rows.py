"""Tokenized SFT rows, rendered exactly as the model sees each conversation at inference.

Every model is evaluated through an OpenAI-compatible server that applies the model's chat template
with the Planner tools and `enable_thinking=False` (CLAUDE.md rule 4.5). A trained assistant turn
must therefore be the continuation of *that* prompt. For Qwen3.5 this rules out the usual "one
conversation, loss on every assistant turn" row:

- the generation prompt ends with an empty thinking block, `<|im_start|>assistant\\n<think>\\n\\n
  </think>\\n\\n`, so every reply at inference follows one;
- in a rendered conversation, only assistant turns *after the last user message* keep that block;
  earlier ones are rendered without it.

So 29% of the trained turns in multi-turn examples would be learned in a context the model never
sees (measured on 2026-12-21, `docs/decisions.md`). Instead, each multi-turn conversation is cut
into one row per user message: the row runs to the last trained assistant turn before the next user
message, and every trained turn in it is checked to start exactly where the inference prompt ends.
Single-turn examples are one row. A tool call's arguments are passed to the template as an object,
as vLLM does before rendering.

Loss covers each trained turn from its first token through `<|im_end|>`, so the model learns to
stop. Every row is checked: the prompt's tokens are a prefix of the row's tokens, and the tokens
with loss decode back to exactly the trained text.
"""

from __future__ import annotations

import json
from collections.abc import Iterator
from dataclasses import dataclass
from typing import Any

from toolsmith.data.sft import SFTExample
from toolsmith.spec import load_tools

END = "<|im_end|>"
IGNORE = -100


class RowError(ValueError):
    """The template or tokenizer does not render a trained turn as it would at inference."""


@dataclass(frozen=True)
class Row:
    source_id: str
    input_ids: list[int]
    labels: list[int]

    @property
    def trained_tokens(self) -> int:
        return sum(1 for x in self.labels if x != IGNORE)

    def as_record(self) -> dict[str, Any]:
        return {"source_id": self.source_id, "input_ids": self.input_ids, "labels": self.labels}


def template_messages(chat: list[dict[str, Any]]) -> list[dict[str, Any]]:
    """OpenAI messages with tool-call arguments parsed into objects, as vLLM passes them."""
    out = []
    for m in chat:
        m = dict(m)
        if m.get("tool_calls"):
            m["tool_calls"] = [
                {**c, "function": {**c["function"], "arguments": _args(c["function"]["arguments"])}}
                for c in m["tool_calls"]
            ]
        out.append(m)
    return out


def _args(arguments: Any) -> Any:
    return json.loads(arguments) if isinstance(arguments, str) else arguments


def render(
    tokenizer: Any, messages: list[dict[str, Any]], tools: list[dict[str, Any]], prompt: bool
) -> str:
    text: str = tokenizer.apply_chat_template(
        messages, tools=tools, tokenize=False, add_generation_prompt=prompt, enable_thinking=False
    )
    return text


def segments(messages: list[dict[str, Any]], trained: list[int]) -> Iterator[tuple[int, list[int]]]:
    """(end, trained indices) per user message: the row is `messages[:end]`."""
    users = [i for i, m in enumerate(messages) if m["role"] == "user"]
    for j, u in enumerate(users):
        nxt = users[j + 1] if j + 1 < len(users) else len(messages)
        seg = [k for k in trained if u < k < nxt]
        if seg:
            yield max(seg) + 1, seg


def build_rows(
    source_id: str,
    messages: list[dict[str, Any]],
    trained: list[int],
    tools: list[dict[str, Any]],
    tokenizer: Any,
) -> list[Row]:
    """Rows for one conversation; `trained` are indices of assistant messages in `messages`."""
    messages = template_messages(messages)
    if any(messages[k]["role"] != "assistant" for k in trained):
        raise RowError(f"{source_id}: a trained index is not an assistant message")
    rows = []
    for end, seg in segments(messages, trained):
        text = render(tokenizer, messages[:end], tools, prompt=False)
        spans = []
        for k in seg:
            prompt = render(tokenizer, messages[:k], tools, prompt=True)
            if not text.startswith(prompt):
                raise RowError(f"{source_id}: turn {k} is not rendered as at inference")
            stop = text.find(END, len(prompt))
            if stop < 0:
                raise RowError(f"{source_id}: turn {k} has no {END}")
            spans.append((len(prompt), stop + len(END), prompt))
        rows.append(_tokenize(source_id, text, spans, tokenizer))
    return rows


def _tokenize(source_id: str, text: str, spans: list[tuple[int, int, str]], tokenizer: Any) -> Row:
    enc = tokenizer(text, add_special_tokens=False, return_offsets_mapping=True)
    ids: list[int] = list(enc["input_ids"])
    offsets: list[tuple[int, int]] = [tuple(o) for o in enc["offset_mapping"]]
    labels = [IGNORE] * len(ids)
    for start, stop, prompt in spans:
        inside = [i for i, (a, b) in enumerate(offsets) if a >= start and b <= stop and b > a]
        prompt_ids = tokenizer(prompt, add_special_tokens=False)["input_ids"]
        if not inside or ids[: len(prompt_ids)] != list(prompt_ids) or inside[0] != len(prompt_ids):
            raise RowError(f"{source_id}: the prompt's tokens are not a prefix of the row's")
        if tokenizer.decode([ids[i] for i in inside]) != text[start:stop]:
            raise RowError(f"{source_id}: trained tokens do not decode to the trained text")
        for i in inside:
            labels[i] = ids[i]
    return Row(source_id, ids, labels)


def planner_rows(ex: SFTExample, tokenizer: Any) -> list[Row]:
    """Rows for a Planner example, with the system prompt and tools all models are evaluated on."""
    chat = ex.chat()  # system message first, so message i of the example is chat[i + 1]
    return build_rows(ex.id, chat, [k + 1 for k in ex.train_on], load_tools(), tokenizer)
