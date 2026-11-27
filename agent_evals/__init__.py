"""agent-evals: test an AI agent with deterministic checks and an LLM judge."""

from .agent import SupportAgent, Trace
from .cases import EvalCase, EvalSuite, load_suite
from .judge import Judge, Verdict
from .runner import compare, run_suite

__all__ = ["SupportAgent", "Trace", "EvalCase", "EvalSuite", "load_suite", "Judge", "Verdict", "run_suite", "compare"]
