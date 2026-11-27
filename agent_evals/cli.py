"""Command line: python -m agent_evals run evals/support.yaml [options]

Exit code 0 = the suite passed the gate, 1 = it didn't. That makes the
harness usable as a CI step that blocks a bad prompt or model change.
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from dotenv import load_dotenv
from rich.console import Console
from rich.padding import Padding
from rich.panel import Panel
from rich.table import Table
from rich.text import Text

from .agent import PROMPTS, SupportAgent
from .cases import load_suite
from .judge import Judge
from .llm import make_config
from .runner import CaseResult, compare, run_suite

console = Console(highlight=False)


def _print_case(r: CaseResult) -> None:
    mark = Text("✔ PASS", style="bold green") if r.passed else Text("✘ FAIL", style="bold red")
    checks_ok = sum(c.passed for c in r.checks)
    check_style = "green" if r.checks_passed else "red"
    score_style = "green" if r.judge.score >= r.pass_score else "red"
    line = Text.assemble(
        mark, "  ", (f"{r.case.id:<18}", "bold"),
        ("checks ", "dim"), (f"{checks_ok}/{len(r.checks)}", check_style), "   ",
        ("judge ", "dim"), (f"{r.judge.score:.1f}", score_style), "   ",
        (f"{r.tokens:>4} tok  {r.trace.latency_ms:>4} ms", "dim"),
    )
    console.print(line)
    tools = ", ".join(r.trace.tools_used) or "no tools"
    console.print(Padding(Text(f"tools: {tools}", style="dim"), (0, 0, 0, 8)))
    for reason in r.failure_reasons():
        console.print(Padding(Text(f"↳ {reason}", style="yellow"), (0, 0, 0, 8)))


def cmd_run(args: argparse.Namespace) -> int:
    load_dotenv()
    suite = load_suite(args.suite)
    cfg = make_config(force_demo=args.demo)
    agent = SupportAgent(cfg.client, cfg.agent_model, prompt_version=args.prompt)
    judge = Judge(cfg.client, cfg.judge_model)

    console.print(Panel.fit(
        Text.assemble(
            ("agent-evals", "bold cyan"), ("  suite ", "dim"), (suite.name, "bold"),
            ("  prompt ", "dim"), (args.prompt, "bold magenta"),
            ("\nagent ", "dim"), (cfg.agent_model, "cyan"), ("  judge ", "dim"), (cfg.judge_model, "cyan"),
            ("  cases ", "dim"), (str(len(suite.cases)), "bold"), ("  pass score ", "dim"), (f"{suite.pass_score}", "bold"),
        ),
        border_style="cyan",
    ))
    if cfg.demo:
        console.print("[bold yellow]Demo mode: scripted AI replies[/] [dim](set a provider key in .env for real runs)[/]\n")

    with console.status("[cyan]Running agent + judge…[/]", spinner="dots") as status:
        def on_result(r: CaseResult) -> None:
            status.stop()
            _print_case(r)
            status.start()

        result = run_suite(suite, agent, judge, on_result=on_result, only=args.only)

    if not result.results:
        console.print("[red]No cases matched --only.[/]")
        return 1

    passed = sum(r.passed for r in result.results)
    table = Table(show_header=False, box=None, padding=(0, 2))
    table.add_row("Pass rate", f"[bold]{passed}/{len(result.results)}[/] ({result.pass_rate:.0%})")
    table.add_row("Avg judge score", f"[bold]{result.avg_score:.2f}[/] / 5")
    table.add_row("Tokens (agent + judge)", f"{result.total_tokens:,}")

    gate_ok = result.pass_rate >= args.min_pass_rate
    if args.baseline and Path(args.baseline).exists():
        cmp = compare(result, args.baseline)
        table.add_row("vs baseline", f"{cmp.baseline_pass_rate:.0%} → {result.pass_rate:.0%}   "
                                     f"score {cmp.baseline_avg_score:.2f} → {result.avg_score:.2f}")
        table.add_row("Regressions", f"[bold red]{', '.join(cmp.regressions)}[/]" if cmp.regressions else "[green]none[/]")
        if cmp.fixes:
            table.add_row("Fixed", f"[green]{', '.join(cmp.fixes)}[/]")
        if args.fail_on_regression and cmp.regressions:
            gate_ok = False

    gate = "[bold green]PASSED[/]" if gate_ok else "[bold red]FAILED[/]"
    table.add_row("Gate", f"{gate} [dim](min pass rate {args.min_pass_rate:.0%})[/]")
    console.print()
    console.print(Panel(table, title="Summary", border_style="green" if gate_ok else "red", expand=False))

    if args.save:
        result.save(args.save)
        console.print(f"[dim]Saved report to {args.save}[/]")
    return 0 if gate_ok else 1


def build_parser() -> argparse.ArgumentParser:
    parser = argparse.ArgumentParser(prog="agent_evals", description="Eval harness for AI agents with LLM-as-judge.")
    sub = parser.add_subparsers(dest="command", required=True)
    run = sub.add_parser("run", help="run an eval suite")
    run.add_argument("suite", help="path to a YAML suite, e.g. evals/support.yaml")
    run.add_argument("--prompt", choices=sorted(PROMPTS), default="v1", help="agent prompt version to test")
    run.add_argument("--baseline", help="earlier report JSON to compare against")
    run.add_argument("--save", help="write this run's report JSON here")
    run.add_argument("--only", nargs="+", help="run only these case ids or tags")
    run.add_argument("--min-pass-rate", type=float, default=0.8, help="gate threshold (default 0.8)")
    run.add_argument("--fail-on-regression", action="store_true", help="fail the gate if any baseline pass now fails")
    run.add_argument("--demo", action="store_true", help="force demo mode (scripted replies)")
    run.set_defaults(func=cmd_run)
    return parser


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    return args.func(args)


if __name__ == "__main__":
    sys.exit(main())
