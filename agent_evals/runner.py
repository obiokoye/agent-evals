"""Run a suite: agent → deterministic checks → judge → aggregate → compare.

A case passes only if every check passes AND the judge's average score is at
least the suite's `pass_score`. Results can be saved as JSON and used as the
baseline for the next run, which is how you catch regressions when you change
a prompt, a model or a tool.
"""

from __future__ import annotations

import json
from dataclasses import asdict, dataclass, field
from datetime import datetime, timezone
from pathlib import Path
from typing import Any, Callable

from .agent import SupportAgent, Trace
from .cases import EvalCase, EvalSuite
from .checks import CheckResult, run_checks
from .judge import Judge, JudgeResult


@dataclass
class CaseResult:
    case: EvalCase
    trace: Trace
    checks: list[CheckResult]
    judge: JudgeResult
    pass_score: float

    @property
    def checks_passed(self) -> bool:
        return all(c.passed for c in self.checks)

    @property
    def passed(self) -> bool:
        return self.checks_passed and self.judge.verdict is not None and self.judge.score >= self.pass_score

    @property
    def tokens(self) -> int:
        t, j = self.trace, self.judge
        return t.prompt_tokens + t.completion_tokens + j.prompt_tokens + j.completion_tokens

    def failure_reasons(self) -> list[str]:
        reasons = [f"{c.name}: {c.detail}" for c in self.checks if not c.passed]
        if self.judge.error:
            reasons.append(self.judge.error)
        elif self.judge.verdict and self.judge.score < self.pass_score:
            reasons.append(f"judge {self.judge.score} < {self.pass_score}: {self.judge.verdict.reason}")
        return reasons


@dataclass
class SuiteResult:
    suite: str
    model: str
    prompt_version: str
    results: list[CaseResult] = field(default_factory=list)

    @property
    def pass_rate(self) -> float:
        return sum(r.passed for r in self.results) / len(self.results) if self.results else 0.0

    @property
    def avg_score(self) -> float:
        scored = [r.judge.score for r in self.results if r.judge.verdict]
        return round(sum(scored) / len(scored), 2) if scored else 0.0

    @property
    def total_tokens(self) -> int:
        return sum(r.tokens for r in self.results)

    def to_dict(self) -> dict[str, Any]:
        return {
            "suite": self.suite,
            "model": self.model,
            "prompt_version": self.prompt_version,
            "created_at": datetime.now(timezone.utc).isoformat(timespec="seconds"),
            "pass_rate": round(self.pass_rate, 3),
            "avg_score": self.avg_score,
            "total_tokens": self.total_tokens,
            "cases": [
                {
                    "id": r.case.id,
                    "passed": r.passed,
                    "score": r.judge.score,
                    "verdict": r.judge.verdict.model_dump() if r.judge.verdict else None,
                    "checks": [asdict(c) for c in r.checks],
                    "tools_used": r.trace.tools_used,
                    "answer": r.trace.answer,
                    "steps": r.trace.steps,
                    "tokens": r.tokens,
                    "latency_ms": r.trace.latency_ms,
                    "failure_reasons": r.failure_reasons(),
                }
                for r in self.results
            ],
        }

    def save(self, path: str | Path) -> None:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        Path(path).write_text(json.dumps(self.to_dict(), indent=2, ensure_ascii=False), encoding="utf-8")


def run_suite(
    suite: EvalSuite,
    agent: SupportAgent,
    judge: Judge,
    on_result: Callable[[CaseResult], None] | None = None,
    only: list[str] | None = None,
) -> SuiteResult:
    out = SuiteResult(suite.name, agent.model, agent.prompt_version)
    for case in suite.cases:
        if only and case.id not in only and not set(only) & set(case.tags):
            continue
        trace = agent.run(case.input)
        result = CaseResult(case, trace, run_checks(case, trace), judge.grade(case, trace), suite.pass_score)
        out.results.append(result)
        if on_result:
            on_result(result)
    return out


@dataclass
class Comparison:
    baseline_pass_rate: float
    baseline_avg_score: float
    regressions: list[str]  # passed before, failing now
    fixes: list[str]  # failing before, passing now


def compare(current: SuiteResult, baseline_path: str | Path) -> Comparison:
    base = json.loads(Path(baseline_path).read_text(encoding="utf-8"))
    before = {c["id"]: c["passed"] for c in base["cases"]}
    now = {r.case.id: r.passed for r in current.results}
    shared = [cid for cid in now if cid in before]
    return Comparison(
        baseline_pass_rate=base["pass_rate"],
        baseline_avg_score=base["avg_score"],
        regressions=[cid for cid in shared if before[cid] and not now[cid]],
        fixes=[cid for cid in shared if not before[cid] and now[cid]],
    )
