"""Markdown + JSON report for a run.

The report is the artifact a reviewer reads, so it states the negative results
too: which tasks produced nothing, and how many candidates died on which gate.
"""

from __future__ import annotations

import json
from collections import Counter
from pathlib import Path

from .loop import RunSummary


def _fmt(x: float, nd: int = 3) -> str:
    return f"{x:.{nd}f}"


def write(summary: RunSummary, out_dir: Path) -> Path:
    accepted = [t for t in summary.trials if t.ok]
    by_kind = Counter(t.error_kind for t in summary.trials if not t.ok)

    lines: list[str] = []
    lines.append("# kernelwright run\n")
    lines.append(
        f"- executor: `{summary.executor_name}`  ·  proposer: `{summary.proposer_name}`\n"
        f"- generations: {summary.budget.max_generations}  ·  "
        f"candidates/gen: {summary.budget.candidates_per_generation}  ·  "
        f"bench rounds: {summary.budget.bench_rounds}\n"
        f"- wall clock: {summary.seconds / 60:.1f} min  ·  "
        f"trials: {len(summary.trials)}  ·  accepted: {len(accepted)}\n"
    )
    if summary.stopped_early:
        lines.append(
            f"- **stopped early**: hit the {summary.budget.max_minutes:g} min wall-clock "
            f"box, so some generations were never proposed\n"
        )

    lines.append("\n## Per task\n")
    lines.append("| task | speedup | 95% CI | correct | gen | status |")
    lines.append("|---|---|---|---|---|---|")
    bar = summary.budget.min_speedup
    for task in summary.tasks:
        winner = summary.archive.accepted(task.id)
        best = summary.archive.best(task.id)
        if winner is not None:
            lines.append(
                f"| {task.id} | {_fmt(winner.speedup)}x | "
                f"{_fmt(winner.speedup_lo)}–{_fmt(winner.speedup_hi)} | "
                f"{winner.shapes_passed}/{winner.shapes_total} | "
                f"{winner.generation} | accepted |"
            )
        elif best is not None:
            lines.append(
                f"| {task.id} | {_fmt(best.speedup)}x | "
                f"{_fmt(best.speedup_lo)}–{_fmt(best.speedup_hi)} | "
                f"{best.shapes_passed}/{best.shapes_total} | {best.generation} | "
                f"rejected: CI lower bound {_fmt(best.speedup_lo)} < {_fmt(bar, 2)} |"
            )
        else:
            lines.append(f"| {task.id} | – | – | – | – | nothing correct was measured |")

    if by_kind:
        lines.append("\n## Why candidates were rejected\n")
        for kind, count in sorted(by_kind.items(), key=lambda kv: -kv[1]):
            lines.append(f"- `{kind}`: {count}")

    if accepted:
        lines.append("\n## Accepted sources\n")
        for t in sorted(accepted, key=lambda t: (t.task_id, -t.speedup)):
            lines.append(
                f"### {t.task_id} · {_fmt(t.speedup)}x "
                f"({_fmt(t.speedup_lo)}–{_fmt(t.speedup_hi)})\n"
                f"```python\n{t.src.strip()}\n```\n"
            )

    report = out_dir / "REPORT.md"
    report.write_text("\n".join(lines) + "\n")

    (out_dir / "results.json").write_text(
        json.dumps(
            {
                "executor": summary.executor_name,
                "proposer": summary.proposer_name,
                "seconds": round(summary.seconds, 1),
                "stopped_early": summary.stopped_early,
                "budget": summary.budget.__dict__,
                "accepted": len(accepted),
                "rejected_by_kind": dict(by_kind),
                "frontier": summary.archive.to_dict(),
            },
            indent=2,
        )
        + "\n"
    )
    return report
