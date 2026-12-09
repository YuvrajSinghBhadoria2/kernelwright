"""CLI: `python -m kernelwright.cli {smoke,run} ...`"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

from . import audit as audit_mod
from . import report, smoke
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
    print(audit_mod.to_markdown(trial, tasks[0], budget))
    return 0 if trial.ok else 1


def main(argv: list[str] | None = None) -> int:
    args = build_parser().parse_args(argv)
    if args.cmd == "smoke":
        return _cmd_smoke(args)
    if args.cmd == "audit":
        return _cmd_audit(args)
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
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
