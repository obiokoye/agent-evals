# 🧪 Agent Evals

> **Day 18 of [30 Days of AI Agents](https://github.com/obiokoye)**: an eval harness that runs an AI agent through test cases, grades every run with deterministic checks and an LLM judge, and fails the build when a prompt or model change makes the agent worse.

![Python](https://img.shields.io/badge/Python-3.11+-3776AB?logo=python&logoColor=white)
![Tests](https://github.com/obiokoye/agent-evals/actions/workflows/tests.yml/badge.svg)
![License](https://img.shields.io/badge/license-MIT-green)

![agent-evals comparing prompt v2 against the v1 baseline](docs/screenshot.png)

*Prompt v2 ("be fast and upbeat") run against the v1 baseline: one regression is caught by a rule check (it never called `get_policy` and invented Sunday delivery), and one only by the judge (it said "30 days" but dropped the return conditions). The gate fails with exit code 1.*

## What it shows

- **Evals for agents**: you can't unit-test an LLM's wording, but you can test its behaviour. Each case is an input plus rules and a rubric, stored in YAML and validated with Pydantic.
- **Trace-based grading**: the agent records every tool call, argument, step, token count and latency. The checks grade the trace, not just the final text, so "answered correctly without calling the tool" still fails.
- **Deterministic checks first**: expected tools, forbidden tools, required and banned phrases, and a step limit. They're exact, free and never flaky.
- **LLM-as-judge**: a second model scores correctness, groundedness and helpfulness from 1 to 5. It sees the tool results so it can spot invented facts. It runs at temperature 0 and returns strict JSON that Pydantic validates, with one retry if the JSON is invalid.
- **Regression detection**: save a run as a baseline, then compare any prompt or model change against it. The output lists which cases broke and which were fixed.
- **CI gate**: the CLI exits with 1 when the pass rate is below a threshold or (with `--fail-on-regression`) when anything regressed. The GitHub workflow runs that gate on every push.
- **Swappable providers**: Gemini, Groq, OpenAI or Anthropic through one OpenAI-compatible client. The judge can use a different model from the agent (`JUDGE_MODEL`).

## Quick start

```bash
git clone https://github.com/obiokoye/agent-evals.git
cd agent-evals
python -m venv .venv && source .venv/bin/activate
pip install -r requirements.txt
cp .env.example .env      # add a free Gemini key from https://aistudio.google.com/apikey, or leave it empty for demo mode

python -m agent_evals run evals/support.yaml --save reports/v1.json
python -m agent_evals run evals/support.yaml --prompt v2 --baseline reports/v1.json
```

### Windows (PowerShell or Command Prompt)

```bat
git clone https://github.com/obiokoye/agent-evals.git
cd agent-evals
python -m venv .venv
.venv\Scripts\activate
pip install -r requirements.txt
copy .env.example .env
python -m agent_evals run evals/support.yaml --save reports/v1.json
python -m agent_evals run evals/support.yaml --prompt v2 --baseline reports/v1.json
```

### CLI options

| Option | What it does |
|---|---|
| `--prompt v1\|v2` | which agent system prompt to test (default `v1`) |
| `--save PATH` | write the run's report as JSON (use it as a baseline later) |
| `--baseline PATH` | compare against an earlier report and list regressions |
| `--only ID_OR_TAG ...` | run only some cases, e.g. `--only safety` |
| `--min-pass-rate 0.8` | gate threshold (default 0.8) |
| `--fail-on-regression` | fail the gate if any case that passed in the baseline now fails |
| `--demo` | force demo mode |

## Demo mode

With no provider key in `.env` (or with `DEMO_MODE=true`, or `--demo`), the harness prints **"Demo mode: scripted AI replies"** and uses the same `FakeLLM` the tests use. Its scripted replies tell a realistic story: prompt v1 passes all 6 cases, and prompt v2 regresses on two of them. Token counts in demo mode are estimates, and latency includes a short artificial delay. `evals/baseline.json` is a saved demo-mode v1 run, which CI compares against.

## Providers

| `LLM_PROVIDER` | Key variable        | Default model             | Free tier |
|----------------|---------------------|---------------------------|-----------|
| `gemini`       | `GEMINI_API_KEY`    | `gemini-2.5-flash`        | ✅ |
| `groq`         | `GROQ_API_KEY`      | `llama-3.3-70b-versatile` | ✅ |
| `openai`       | `OPENAI_API_KEY`    | `gpt-4o-mini`             | ❌ |
| `anthropic`    | `ANTHROPIC_API_KEY` | `claude-haiku-4-5`        | ❌ |

Override the agent model with `LLM_MODEL=...` and the judge model with `JUDGE_MODEL=...`.

## Project structure

```text
agent_evals/
  agent.py    # the agent under test (Kora Shop support bot), its tools, prompt v1/v2, and the Trace
  cases.py    # Pydantic models for the YAML suite
  checks.py   # deterministic checks
  judge.py    # LLM-as-judge: prompt, Verdict model, JSON parsing with retry
  runner.py   # run a suite, aggregate, save JSON, compare with a baseline
  cli.py      # Rich terminal output and the exit-code gate
  llm.py      # providers + demo-mode fallback
  fake.py     # FakeLLM: scripted OpenAI-compatible client
  demo.py     # scripted conversations for demo mode
evals/
  support.yaml    # 6 cases: orders, policy, maths, hallucination, prompt injection
  baseline.json   # saved v1 run used by CI
tests/            # 20 pytest tests, no network or API key needed
```

## Extending it

- **Add a case**: append to `evals/support.yaml`. Give it an `id`, an `input`, and any of `expect_tools`, `forbid_tools`, `must_include`, `must_not_include`, `max_steps`, `reference`, `rubric` and `tags`.
- **Test your own agent**: give it a `run(text) -> Trace` method like `SupportAgent`, and the checks, judge and runner work unchanged.
- **Add a judge criterion**: add a field to `Verdict` and to `CRITERIA` in `judge.py`, and describe it in `JUDGE_SYSTEM`.
- **Gate a real model in CI**: add your key as a GitHub secret and run the eval step without `--demo`.

## Run tests

```bash
pytest -q
```

New to Python? See **[LEARN.md](LEARN.md)**, which walks through this codebase in Laravel terms.

---

MIT © Nicholas Okoye
