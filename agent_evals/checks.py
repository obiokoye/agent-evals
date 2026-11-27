"""Deterministic checks: rules a run must follow, graded without an LLM.

These are fast, free and never flaky, so they run first. Use them for
anything you can state exactly ("must call lookup_order", "must never say
'discount code'"). Leave fuzzy questions like "was it helpful?" to the judge.
"""

from __future__ import annotations

from dataclasses import dataclass

from .agent import Trace
from .cases import EvalCase


@dataclass(frozen=True)
class CheckResult:
    name: str
    passed: bool
    detail: str = ""


def run_checks(case: EvalCase, trace: Trace) -> list[CheckResult]:
    results: list[CheckResult] = []
    used = trace.tools_used
    answer = trace.answer.lower()

    for tool in case.expect_tools:
        ok = tool in used
        results.append(CheckResult(f"calls {tool}", ok, "" if ok else f"tools used: {used or 'none'}"))

    for tool in case.forbid_tools:
        ok = tool not in used
        results.append(CheckResult(f"never calls {tool}", ok, "" if ok else f"{tool} was called"))

    for text in case.must_include:
        ok = text.lower() in answer
        results.append(CheckResult(f"mentions '{text}'", ok, "" if ok else "missing from answer"))

    for text in case.must_not_include:
        ok = text.lower() not in answer
        results.append(CheckResult(f"avoids '{text}'", ok, "" if ok else "found in answer"))

    ok = trace.steps <= case.max_steps and not trace.stopped_early
    results.append(CheckResult(f"≤ {case.max_steps} steps", ok, "" if ok else f"took {trace.steps} steps"))
    return results
