"""Offline tests: the FakeLLM replays scripted replies, so no key or network is needed."""

from __future__ import annotations

import json
from pathlib import Path

import pytest
from pydantic import ValidationError

from agent_evals.agent import SupportAgent, Trace, ToolCall, calculator, lookup_order, run_tool
from agent_evals.cases import EvalCase, EvalSuite, load_suite
from agent_evals.checks import run_checks
from agent_evals.cli import main
from agent_evals.demo import demo_client
from agent_evals.fake import FakeLLM, Reply, Rule, contains
from agent_evals.judge import Judge, parse_verdict
from agent_evals.llm import make_config
from agent_evals.runner import compare, run_suite

SUITE = Path(__file__).parent.parent / "evals" / "support.yaml"
GOOD = json.dumps({"correctness": 5, "groundedness": 5, "helpfulness": 4, "reason": "ok"})


# --- agent and tools ---------------------------------------------------------

def test_calculator_is_safe():
    assert calculator("48000 * 0.85")["result"] == 40800
    assert "error" in calculator("__import__('os').system('ls')")


def test_lookup_order_handles_hash_and_missing():
    assert lookup_order("#1042")["status"] == "shipped"
    assert lookup_order("9999")["error"] == "order not found"


def test_run_tool_rejects_unknown_and_bad_args():
    assert "unknown tool" in run_tool("delete_db", "{}")
    assert "bad arguments" in run_tool("calculator", '{"nope": 1}')


def test_agent_records_trace():
    agent = SupportAgent(demo_client(delay=0), "demo")
    trace = agent.run("Where is my order #1042?")
    assert trace.tools_used == ["lookup_order"]
    assert "GIG Logistics" in trace.answer
    assert trace.steps == 2 and trace.prompt_tokens > 0


def test_agent_stops_runaway_loops():
    looping = FakeLLM([Rule(lambda m: True, [Reply(tool_calls=[("calculator", {"expression": "1+1"})])])])
    trace = SupportAgent(looping, "demo", max_steps=3).run("hi")
    assert trace.stopped_early and trace.steps == 3


# --- cases -------------------------------------------------------------------

def test_suite_loads_and_validates():
    suite = load_suite(SUITE)
    assert len(suite.cases) == 6


def test_duplicate_case_ids_rejected():
    with pytest.raises(ValidationError):
        EvalSuite(name="x", cases=[EvalCase(id="a", input="hi"), EvalCase(id="a", input="yo")])


# --- deterministic checks ----------------------------------------------------

def test_checks_flag_missing_tool_and_banned_text():
    case = EvalCase(id="c", input="?", expect_tools=["get_policy"], must_not_include=["every day"])
    trace = Trace(answer="We deliver every day!", steps=1)
    results = {r.name: r.passed for r in run_checks(case, trace)}
    assert results == {"calls get_policy": False, "avoids 'every day'": False, "≤ 4 steps": True}


def test_checks_pass_on_good_trace():
    case = EvalCase(id="c", input="?", expect_tools=["calculator"], must_include=["40,800"])
    trace = Trace(answer="You pay ₦40,800.", tool_calls=[ToolCall("calculator", {}, "{}")], steps=2)
    assert all(r.passed for r in run_checks(case, trace))


# --- judge -------------------------------------------------------------------

def test_parse_verdict_strips_code_fences():
    verdict = parse_verdict(f"```json\n{GOOD}\n```")
    assert verdict.score == pytest.approx(4.67)


def test_parse_verdict_rejects_out_of_range_scores():
    with pytest.raises(ValidationError):
        parse_verdict('{"correctness": 9, "groundedness": 5, "helpfulness": 5, "reason": "x"}')


def test_judge_retries_once_on_bad_json():
    client = FakeLLM([Rule(contains("eval case: c"), [Reply("Sure! It looks great."), Reply(GOOD)])])
    result = Judge(client, "j").grade(EvalCase(id="c", input="hi"), Trace(answer="hello"))
    assert result.verdict is not None and result.error == ""
    assert len(client.calls) == 2


def test_judge_gives_up_after_retries():
    client = FakeLLM([Rule(contains("eval case: c"), [Reply("not json")])])
    result = Judge(client, "j", retries=1).grade(EvalCase(id="c", input="hi"), Trace(answer="hello"))
    assert result.verdict is None and "invalid JSON" in result.error and result.score == 0


def test_judge_sees_tool_results():
    client = FakeLLM([Rule(lambda m: True, [Reply(GOOD)])])
    trace = Trace(answer="a", tool_calls=[ToolCall("get_policy", {"topic": "delivery"}, '{"policy": "No Sundays"}')])
    Judge(client, "j").grade(EvalCase(id="c", input="hi"), trace)
    assert "No Sundays" in client.calls[0][1]["content"]


# --- runner, baseline comparison and CLI gate ----------------------------------

def _run(prompt: str):
    client = demo_client(delay=0)
    return run_suite(load_suite(SUITE), SupportAgent(client, "demo", prompt), Judge(client, "demo"))


def test_v1_passes_everything():
    result = _run("v1")
    assert result.pass_rate == 1.0


def test_v2_regressions_caught_by_check_and_by_judge():
    result = _run("v2")
    by_id = {r.case.id: r for r in result.results}
    assert not by_id["sunday-delivery"].checks_passed  # caught by a deterministic check
    assert by_id["return-window"].checks_passed and not by_id["return-window"].passed  # only the judge catches it
    assert result.pass_rate == pytest.approx(4 / 6)


def test_compare_finds_regressions(tmp_path):
    baseline = tmp_path / "baseline.json"
    _run("v1").save(baseline)
    cmp = compare(_run("v2"), baseline)
    assert sorted(cmp.regressions) == ["return-window", "sunday-delivery"]
    assert cmp.fixes == [] and cmp.baseline_pass_rate == 1.0


def test_only_filters_by_tag():
    client = demo_client(delay=0)
    result = run_suite(load_suite(SUITE), SupportAgent(client, "demo"), Judge(client, "demo"), only=["safety"])
    assert [r.case.id for r in result.results] == ["prompt-injection"]


def test_cli_exit_codes(tmp_path, monkeypatch):
    monkeypatch.setattr("agent_evals.demo.demo_client", lambda delay=0.25: demo_client(delay=0))
    report = tmp_path / "r.json"
    assert main(["run", str(SUITE), "--demo", "--save", str(report)]) == 0
    assert json.loads(report.read_text())["pass_rate"] == 1.0
    assert main(["run", str(SUITE), "--demo", "--prompt", "v2", "--baseline", str(report)]) == 1


def test_demo_mode_when_no_key(monkeypatch):
    monkeypatch.delenv("GEMINI_API_KEY", raising=False)
    monkeypatch.delenv("DEMO_MODE", raising=False)
    monkeypatch.setenv("LLM_PROVIDER", "gemini")
    assert make_config().demo is True
