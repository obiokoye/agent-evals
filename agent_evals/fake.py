"""A fake OpenAI-compatible client that replays scripted replies.

Tests and demo mode both use it, so the whole eval pipeline (agent, tools,
judge, report) runs with no API key and no network. It mimics just enough of
`openai.OpenAI().chat.completions.create(...)` for this project.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass, field
from types import SimpleNamespace as NS
from typing import Any, Callable

Messages = list[dict[str, Any]]


@dataclass
class Reply:
    """One scripted model turn: plain text, or a list of tool calls."""

    content: str = ""
    tool_calls: list[tuple[str, dict[str, Any]]] = field(default_factory=list)


@dataclass
class Rule:
    """When `when(messages)` is true, reply with `replies[step]`.

    `step` is the number of assistant turns so far, so a rule can script a
    whole exchange: call a tool, then answer (or send bad JSON, then fix it).
    """

    when: Callable[[Messages], bool]
    replies: list[Reply]


def contains(*needles: str) -> Callable[[Messages], bool]:
    """Match when every needle appears in the system prompt or first user message."""

    def match(messages: Messages) -> bool:
        system = next((m["content"] for m in messages if m["role"] == "system"), "")
        user = next((m["content"] for m in messages if m["role"] == "user"), "")
        haystack = f"{system}\n{user}".lower()
        return all(n.lower() in haystack for n in needles)

    return match


def _estimate_tokens(text: str) -> int:
    return max(1, len(text) // 4)


class _Completions:
    def __init__(self, owner: "FakeLLM") -> None:
        self._owner = owner

    def create(self, *, model: str, messages: Messages, **kwargs: Any) -> Any:
        return self._owner._respond(messages)


class FakeLLM:
    def __init__(self, rules: list[Rule], delay: float = 0.0) -> None:
        self.rules = rules
        self.delay = delay
        self.calls: list[Messages] = []
        self.chat = NS(completions=_Completions(self))

    def _respond(self, messages: Messages) -> Any:
        self.calls.append([dict(m) for m in messages])
        if self.delay:
            time.sleep(self.delay)

        step = sum(1 for m in messages if m["role"] == "assistant")

        for rule in self.rules:
            if rule.when(messages):
                reply = rule.replies[min(step, len(rule.replies) - 1)]
                break
        else:
            reply = Reply("I'm not sure how to help with that.")

        tool_calls = [
            NS(id=f"call_{step}_{i}", type="function", function=NS(name=name, arguments=json.dumps(args)))
            for i, (name, args) in enumerate(reply.tool_calls)
        ] or None
        prompt_text = "".join(str(m.get("content") or "") for m in messages)
        completion_text = reply.content + "".join(json.dumps(a) for _, a in reply.tool_calls)
        usage = NS(prompt_tokens=_estimate_tokens(prompt_text), completion_tokens=_estimate_tokens(completion_text))
        message = NS(content=reply.content or None, tool_calls=tool_calls)
        return NS(choices=[NS(message=message)], usage=usage)
