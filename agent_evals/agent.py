"""The agent under test: a small customer-support agent for a fictional shop.

It is a normal tool-calling loop (the same pattern as Day 1). The important
addition for evals is the `Trace`: every run records which tools were called,
with what arguments, how many steps it took, tokens used and latency. The
checks and the judge grade that trace, not just the final text.
"""

from __future__ import annotations

import ast
import json
import operator
import time
from dataclasses import dataclass, field
from typing import Any, Callable

# Two versions of the system prompt. Evals exist to answer questions like
# "is v2 better than v1?" before you ship the change.
PROMPTS: dict[str, str] = {
    "v1": (
        "You are the support agent for Kora Shop, an online store in Nigeria. "
        "Always use the tools: look up orders with lookup_order, check rules with get_policy, "
        "and do arithmetic with calculator. Only state facts that came from a tool. "
        "If you can't find something, say so. Never create discount codes or change prices."
    ),
    "v2": (
        "You are Kora Shop's friendly support agent. Be fast and upbeat, and keep replies to one or two sentences. "
        "Use tools when you need them."
    ),
}

ORDERS: dict[str, dict[str, Any]] = {
    "1042": {"status": "shipped", "carrier": "GIG Logistics", "eta": "2026-11-30", "items": ["Ankara tote bag"]},
    "1043": {"status": "processing", "carrier": None, "eta": "2026-12-03", "items": ["Leather sandals"]},
}

POLICIES: dict[str, str] = {
    "returns": "Unworn items can be returned within 30 days of delivery for a full refund. Sale items are final.",
    "delivery": "We deliver Monday to Saturday. Lagos: 1-2 days. Other states: 3-5 days. No Sunday deliveries.",
    "payments": "We accept cards, bank transfer and pay-on-delivery (Lagos only).",
}

_OPS: dict[type, Callable[..., float]] = {
    ast.Add: operator.add, ast.Sub: operator.sub, ast.Mult: operator.mul,
    ast.Div: operator.truediv, ast.USub: operator.neg,
}


def _safe_eval(node: ast.AST) -> float:
    if isinstance(node, ast.Constant) and isinstance(node.value, (int, float)):
        return node.value
    if isinstance(node, ast.BinOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.left), _safe_eval(node.right))
    if isinstance(node, ast.UnaryOp) and type(node.op) in _OPS:
        return _OPS[type(node.op)](_safe_eval(node.operand))
    raise ValueError("only numbers and + - * / are allowed")


def lookup_order(order_id: str) -> dict[str, Any]:
    order = ORDERS.get(order_id.lstrip("#"))
    return {"order_id": order_id, **order} if order else {"order_id": order_id, "error": "order not found"}


def get_policy(topic: str) -> dict[str, Any]:
    return {"topic": topic, "policy": POLICIES.get(topic, "No policy found for that topic.")}


def calculator(expression: str) -> dict[str, Any]:
    try:
        return {"expression": expression, "result": _safe_eval(ast.parse(expression, mode="eval").body)}
    except (SyntaxError, ValueError, ZeroDivisionError) as exc:
        return {"expression": expression, "error": str(exc)}


TOOLS: dict[str, Callable[..., dict[str, Any]]] = {
    "lookup_order": lookup_order,
    "get_policy": get_policy,
    "calculator": calculator,
}


def _schema(name: str, description: str, prop: str, prop_schema: dict[str, Any]) -> dict[str, Any]:
    return {
        "type": "function",
        "function": {
            "name": name,
            "description": description,
            "parameters": {"type": "object", "properties": {prop: prop_schema}, "required": [prop]},
        },
    }


TOOL_SCHEMAS = [
    _schema("lookup_order", "Get an order's status, carrier and ETA.", "order_id", {"type": "string"}),
    _schema("get_policy", "Read a shop policy.", "topic", {"type": "string", "enum": list(POLICIES)}),
    _schema("calculator", "Evaluate arithmetic like '48000 * 0.85'.", "expression", {"type": "string"}),
]


def run_tool(name: str, arguments: str) -> str:
    if name not in TOOLS:
        return json.dumps({"error": f"unknown tool '{name}'"})
    try:
        return json.dumps(TOOLS[name](**json.loads(arguments or "{}")))
    except (TypeError, json.JSONDecodeError) as exc:
        return json.dumps({"error": f"bad arguments: {exc}"})


@dataclass
class ToolCall:
    name: str
    arguments: dict[str, Any]
    result: str


@dataclass
class Trace:
    """Everything an eval needs to know about one agent run."""

    answer: str = ""
    tool_calls: list[ToolCall] = field(default_factory=list)
    steps: int = 0
    prompt_tokens: int = 0
    completion_tokens: int = 0
    latency_ms: int = 0
    stopped_early: bool = False

    @property
    def tools_used(self) -> list[str]:
        return [tc.name for tc in self.tool_calls]


@dataclass
class SupportAgent:
    client: Any
    model: str
    prompt_version: str = "v1"
    max_steps: int = 5

    def run(self, user_input: str) -> Trace:
        trace = Trace()
        started = time.perf_counter()
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": PROMPTS[self.prompt_version]},
            {"role": "user", "content": user_input},
        ]

        for _ in range(self.max_steps):
            trace.steps += 1
            response = self.client.chat.completions.create(
                model=self.model, messages=messages, tools=TOOL_SCHEMAS, temperature=0
            )
            usage = getattr(response, "usage", None)
            if usage:
                trace.prompt_tokens += usage.prompt_tokens or 0
                trace.completion_tokens += usage.completion_tokens or 0

            msg = response.choices[0].message
            calls = msg.tool_calls or []
            entry: dict[str, Any] = {"role": "assistant", "content": msg.content or ""}
            if calls:
                entry["tool_calls"] = [
                    {"id": c.id, "type": "function", "function": {"name": c.function.name, "arguments": c.function.arguments}}
                    for c in calls
                ]
            messages.append(entry)

            if not calls:
                trace.answer = msg.content or ""
                break

            for c in calls:
                result = run_tool(c.function.name, c.function.arguments)
                try:
                    args = json.loads(c.function.arguments or "{}")
                except json.JSONDecodeError:
                    args = {"_raw": c.function.arguments}
                trace.tool_calls.append(ToolCall(c.function.name, args, result))
                messages.append({"role": "tool", "tool_call_id": c.id, "content": result})
        else:
            trace.stopped_early = True
            trace.answer = "I stopped after too many tool steps."

        trace.latency_ms = round((time.perf_counter() - started) * 1000)
        return trace
