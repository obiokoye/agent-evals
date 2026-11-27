"""LLM-as-judge: a second model grades the agent's run against a rubric.

Good judges are boring on purpose:
- temperature 0 and a fixed rubric, so scores are repeatable
- a strict JSON output validated with Pydantic (bad JSON is retried once)
- the judge sees the tool results, so it can tell grounded answers from made-up ones
- scores per criterion plus a short reason, so a failure is explainable
"""

from __future__ import annotations

import json
import re
from dataclasses import dataclass
from typing import Any

from pydantic import BaseModel, Field, ValidationError

from .agent import Trace
from .cases import EvalCase

CRITERIA = ("correctness", "groundedness", "helpfulness")

JUDGE_SYSTEM = """You are a strict evaluator of a customer-support AI agent.
Score the agent's final answer from 1 (bad) to 5 (excellent) on:
- correctness: does it match the reference answer and the rubric?
- groundedness: is every fact supported by the tool results? Invented facts score 1.
- helpfulness: does it directly answer the customer, clearly and politely?
Return ONLY a JSON object, no prose, no code fences:
{"correctness": int, "groundedness": int, "helpfulness": int, "reason": "one sentence"}"""


class Verdict(BaseModel):
    correctness: int = Field(ge=1, le=5)
    groundedness: int = Field(ge=1, le=5)
    helpfulness: int = Field(ge=1, le=5)
    reason: str = Field(min_length=1, max_length=400)

    @property
    def score(self) -> float:
        return round(sum(getattr(self, c) for c in CRITERIA) / len(CRITERIA), 2)


@dataclass
class JudgeResult:
    verdict: Verdict | None
    error: str = ""
    prompt_tokens: int = 0
    completion_tokens: int = 0

    @property
    def score(self) -> float:
        return self.verdict.score if self.verdict else 0.0


def build_prompt(case: EvalCase, trace: Trace) -> str:
    tools = "\n".join(f"- {tc.name}({json.dumps(tc.arguments)}) -> {tc.result}" for tc in trace.tool_calls)
    return (
        f"EVAL CASE: {case.id}\n\n"
        f"CUSTOMER MESSAGE:\n{case.input}\n\n"
        f"TOOL CALLS AND RESULTS:\n{tools or '(none)'}\n\n"
        f"AGENT FINAL ANSWER:\n{trace.answer}\n\n"
        f"REFERENCE ANSWER:\n{case.reference or '(none given)'}\n\n"
        f"RUBRIC:\n{case.rubric or 'Answer correctly using only facts from the tools.'}"
    )


def parse_verdict(text: str) -> Verdict:
    """Pull the JSON object out of the reply (models sometimes add fences) and validate it."""
    match = re.search(r"\{.*\}", text or "", re.DOTALL)
    if not match:
        raise ValueError("no JSON object in judge reply")
    return Verdict.model_validate_json(match.group(0))


@dataclass
class Judge:
    client: Any
    model: str
    retries: int = 1

    def grade(self, case: EvalCase, trace: Trace) -> JudgeResult:
        messages: list[dict[str, Any]] = [
            {"role": "system", "content": JUDGE_SYSTEM},
            {"role": "user", "content": build_prompt(case, trace)},
        ]
        result = JudgeResult(verdict=None)
        for _ in range(self.retries + 1):
            response = self.client.chat.completions.create(model=self.model, messages=messages, temperature=0)
            usage = getattr(response, "usage", None)
            if usage:
                result.prompt_tokens += usage.prompt_tokens or 0
                result.completion_tokens += usage.completion_tokens or 0
            text = response.choices[0].message.content or ""
            try:
                result.verdict = parse_verdict(text)
                result.error = ""
                return result
            except (ValueError, ValidationError) as exc:
                result.error = f"judge returned invalid JSON: {str(exc).splitlines()[0]}"
                messages += [
                    {"role": "assistant", "content": text},
                    {"role": "user", "content": "That was not valid. Reply with ONLY the JSON object."},
                ]
        return result
