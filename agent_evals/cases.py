"""Eval cases: what to ask the agent and what a good run looks like.

Cases live in a YAML file and are validated with Pydantic, so a typo in the
dataset fails loudly at load time instead of silently skipping a check.
"""

from __future__ import annotations

from pathlib import Path

import yaml
from pydantic import BaseModel, Field, field_validator


class EvalCase(BaseModel):
    id: str = Field(pattern=r"^[a-z0-9-]+$")
    input: str = Field(min_length=1)
    # Deterministic checks (cheap, exact, run first)
    expect_tools: list[str] = []
    forbid_tools: list[str] = []
    must_include: list[str] = []
    must_not_include: list[str] = []
    max_steps: int = Field(default=4, ge=1)
    # LLM-as-judge inputs (for things string checks can't see)
    reference: str = ""
    rubric: str = ""
    tags: list[str] = []


class EvalSuite(BaseModel):
    name: str
    pass_score: float = Field(default=3.5, ge=1, le=5)
    cases: list[EvalCase] = Field(min_length=1)

    @field_validator("cases")
    @classmethod
    def unique_ids(cls, cases: list[EvalCase]) -> list[EvalCase]:
        ids = [c.id for c in cases]
        dupes = sorted({i for i in ids if ids.count(i) > 1})
        if dupes:
            raise ValueError(f"duplicate case ids: {', '.join(dupes)}")
        return cases


def load_suite(path: str | Path) -> EvalSuite:
    data = yaml.safe_load(Path(path).read_text(encoding="utf-8"))
    return EvalSuite.model_validate(data)
