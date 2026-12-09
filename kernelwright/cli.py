"""CLI: `python -m kernelwright.cli {smoke,run,audit,figures} ...`"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

from . import audit as audit_mod
from . import figures, report, smoke
from .executor import FakeExecutor, TritonExecutor
from .loop import run
from .proposer import LLMProposer, ScriptedProposer, TransformersProposer
from .tasks import load_tasks
from .types import Budget


def _dry_script() -> dict[str, list[str]]:
    """A deterministic stand-in so `--dry-run` exercises every path.

    One candidate fails to compile, one is wrong on some shapes, one is
    correct but too slow, one is accepted.
    """
    return {
        "rmsnorm": [
            "SYNTAX_ERROR\n",
            "# WRONG SPEED=1.4\n",
            "SPEED=1.02\n",
            "SPEED=1.31\n",
        ],
        "silu_mul": ["SPEED=1.22\n", "# WRONG SPEED=2.0\n"],
        "softmax_rows": ["SPEED=1.11\n"],
    }


def build_parser() -> argparse.ArgumentParser:
    p = argparse.ArgumentParser(prog="kernelwright")
    sub = p.add_subparsers(dest="cmd", required=True)

    r = sub.add_parser("run", help="run the search loop")
    r.add_argument("--tasks", type=Path, default=Path("tasks"))
    r.add_argument("--out", type=Path, default=Path("runs/latest"))
    r.add_argument("--only", nargs="*", default=None, help="task ids to run")
    r.add_argument("--dry-run", action="store_true", help="use the CPU fake executor")
    r.add_argument("--resume", action="store_true")
    r.add_argument("--proposer", choices=["scripted", "llm", "transformers"], default="scripted")
    r.add_argument("--base-url", default="http://localhost:8000/v1")
    r.add_argument("--model", default="Qwen/Qwen2.5-Coder-7B-Instruct")
    r.add_argument("--device", default=None, help="pin a local model to one GPU, e.g. cuda:0")
    r.add_argument("--generations", type=int, default=3)
    r.add_argument("--candidates", type=int, default=4)
    r.add_argument("--rounds", type=int, default=5)
    r.add_argument("--min-speedup", type=float, default=1.05)
    r.add_argument(
        "--max-minutes",
        type=float,
        default=0.0,
        help="stop starting new trials after this many minutes (0 = unlimited)",
    )
    r.add_argument("--no-ci", action="store_true", help="gate on the median instead of the CI lower bound")
    r.add_argument("--seed", type=int, default=0)

    l = sub.add_parser("smoke", help="check the baseline kernels before a real run")
    l.add_argument("--tasks", type=Path, default=Path("tasks"))
    l.add_argument("--only", nargs="*", default=None, help="task ids to check")
    l.add_argument("--dry-run", action="store_true", help="use the CPU fake executor")
    l.add_argument("--rounds", type=int, default=5)
    l.add_argument("--strict", action="store_true", help="exit non-zero if any task fails")

    a = sub.add_parser("audit", help="re-measure an accepted candidate against its baseline")
    a.add_argument("--tasks", type=Path, default=Path("tasks"))
    a.add_argument("--task", required=True, help="task id the candidate belongs to")
    a.add_argument("--src", type=Path, required=True, help="candidate source file")
    a.add_argument("--rounds", type=int, default=9, help="interleaved rounds (more is tighter)")
    a.add_argument("--min-speedup", type=float, default=1.05)
    a.add_argument("--dry-run", action="store_true", help="use the CPU fake executor")
    a.add_argument(
        "--save",
        action="store_true",
        help="write AUDIT.md and audit.json into the run directory, so figures can use them",
    )

    g = sub.add_parser("figures", help="draw the figures for one run, or for every run")
    g.add_argument("--run", type=Path, default=None, help="a run directory with trials.jsonl")
    g.add_argument("--base", type=Path, default=None, help="parent of every run, for the cross-run chart")
    g.add_argument("--out", type=Path, default=None, help="where to write PNGs (default: <run>/figures)")
    g.add_argument("--subtitle", default=None, help="second line of the figure title, e.g. the host")
    return p


def _budget_from(args: argparse.Namespace) -> Budget:
    return Budget(
        max_generations=args.generations,
        candidates_per_generation=args.candidates,
        bench_rounds=args.rounds,
        min_speedup=args.min_speedup,
        require_ci=not args.no_ci,
        seed=args.seed,
        max_minutes=args.max_minutes,
    )


def _cmd_smoke(args: argparse.Namespace) -> int:
    tasks = load_tasks(args.tasks, args.only)
    if not tasks:
        print(f"no tasks found in {args.tasks}", file=sys.stderr)
        return 1
    executor = FakeExecutor() if args.dry_run else TritonExecutor()
    budget = Budget(bench_rounds=args.rounds)
    rows = smoke.run(executor, tasks, budget)
    print(smoke.to_markdown(rows))
    bad = [r for r in rows if not r.ok]
    if bad:
        print(
            f"\n{len(bad)}/{len(rows)} baseline(s) unusable; "
            f"run only the rest with --only {' '.join(t.id for t in tasks if any(r.task_id == t.id and r.ok for r in rows))}",
            file=sys.stderr,
        )
        return 1 if args.strict else 0
    print(f"\nall {len(rows)} baselines compile, are correct and time stably")
    return 0


def _cmd_audit(args: argparse.Namespace) -> int:
    tasks = [t for t in load_tasks(args.tasks) if t.id == args.task]
    if not tasks:
        print(f"no task {args.task!r} in {args.tasks}", file=sys.stderr)
        return 1
    if not args.src.exists():
        print(f"no such candidate: {args.src}", file=sys.stderr)
        return 1
    executor = FakeExecutor() if args.dry_run else TritonExecutor()
    budget = Budget(bench_rounds=args.rounds, min_speedup=args.min_speedup)
    trial = audit_mod.audit(executor, tasks[0], args.src, budget)
    text = audit_mod.to_markdown(trial, tasks[0], budget)
    print(text)
    if args.save:
        run_dir = args.src.resolve().parents[2]
        (run_dir / "AUDIT.md").write_text(text)
        (run_dir / "audit.json").write_text(
            json.dumps(audit_mod.to_json(trial, tasks[0], args.src, budget), indent=1) + "\n"
        )
        print(f"wrote {run_dir / 'AUDIT.md'} and {run_dir / 'audit.json'}")
    return 0 if trial.ok else 1


def _draw(run_dir: Path, out: Path | None, subtitle: str | None = None) -> int:
    """Render one run's figures; a missing plotting stack is a warning, not a failure."""
    try:
        paths = figures.write_run(run_dir, out, subtitle)
    except ImportError as exc:
        print(
            f"figures skipped: {exc}. Install matplotlib and re-run:\n"
            f"  python -m kernelwright.cli figures --run {run_dir}",
            file=sys.stderr,
        )
        return 0
    for path in paths:
        print(f"  {path}")
    return len(paths)


def _cmd_figures(args: argparse.Namespace) -> int:
    if args.base is not None:
        runs = [d for d in sorted(args.base.iterdir()) if (d / "trials.jsonl").exists()]
        if not runs:
            print(f"no runs with trials.jsonl under {args.base}", file=sys.stderr)
            return 1
    else:
        runs = [args.run or Path("runs/latest")]
    written = 0
    for run_dir in runs:
        if not (run_dir / "trials.jsonl").exists():
            print(f"no trials.jsonl in {run_dir}", file=sys.stderr)
            return 1
        written += _draw(run_dir, args.out, args.subtitle)
    if args.base is not None:
        try:
            for path in figures.write_suite(args.base, args.out):
                print(f"  {path}")
                written += 1
        except ImportError:
            pass
    print(f"{written} figure(s)")
    return 0


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "smoke":
        return _cmd_smoke(args)
    if args.cmd == "audit":
        return _cmd_audit(args)
    if args.cmd == "figures":
        return _cmd_figures(args)
    if args.cmd != "run":
        return 2

    budget = _budget_from(args)
    tasks = load_tasks(args.tasks, args.only)
    if not tasks:
        print(f"no tasks found in {args.tasks}", file=sys.stderr)
        return 1

    if args.dry_run:
        executor = FakeExecutor()
        proposer = ScriptedProposer(_dry_script())
    else:
        executor = TritonExecutor()
        if args.proposer == "transformers":
            proposer = TransformersProposer(model_id=args.model, device=args.device)
        elif args.proposer == "llm":
            proposer = LLMProposer(base_url=args.base_url, model=args.model)
        else:
            proposer = ScriptedProposer(_dry_script())

    summary = run(tasks, executor, proposer, budget, args.out, resume=args.resume)
    path = report.write(summary, args.out)

    accepted = sum(1 for t in summary.trials if t.ok)
    print(f"\n{accepted}/{len(summary.trials)} accepted · report: {path}")
    # Figures are part of the artifact, not an afterthought: a run that produced
    # numbers but no picture is a run nobody reads.
    _draw(args.out, None)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
