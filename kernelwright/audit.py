"""Re-measure a candidate that was accepted earlier.

A win claimed in a report is only worth the source it was measured on. This
takes that source, runs the same gate against the same baseline, and prints the
per-shape numbers the pooled CI hides — the thing a reviewer asks first: *1.5x
on which shape?*

It is also the regression test for a claim: if upstream changes the baseline, or
the kernel only won because a shape happened to be in L2, this shows it.
"""

from __future__ import annotations

from pathlib import Path

from .executor import Executor
from .types import Budget, Task, Trial
from .verify import run_trial


def audit(executor: Executor, task: Task, src_path: Path, budget: Budget) -> Trial:
    baseline = executor.compile(task.baseline_src, task.entry)
    return run_trial(executor, task, baseline, src_path.read_text(), 0, 0, budget)


def to_json(trial: Trial, task: Task, src_path: Path, budget: Budget) -> dict:
    """The audit as data, so figures and the report can consume it."""
    return {
        "task_id": task.id,
        "src": str(src_path),
        "verdict": "PASSED" if trial.ok else f"FAILED ({trial.error_kind})",
        "bar": budget.min_speedup,
        "correct": f"{trial.shapes_passed}/{trial.shapes_total}",
        "rounds": max((r.get("rounds", 0) for r in trial.meta.get("per_shape", [])), default=0),
        "pooled": {
            "speedup": round(trial.speedup, 4),
            "lo": round(trial.speedup_lo, 4),
            "hi": round(trial.speedup_hi, 4),
        },
        "shapes": [
            {
                "shape": list(r["shape"]),
                "speedup": r["speedup"],
                "lo": r["lo"],
                "hi": r["hi"],
                "ms_baseline": r["ms_baseline"],
                "rounds": r["rounds"],
            }
            for r in trial.meta.get("per_shape", [])
        ],
        "error": trial.error,
    }


def to_markdown(trial: Trial, task: Task, budget: Budget) -> str:
    verdict = "PASSED" if trial.ok else f"FAILED ({trial.error_kind})"
    lines = [
        f"# audit: {task.id}",
        "",
        f"- verdict: **{verdict}**",
        f"- pooled speedup: {trial.speedup:.3f}x (95% CI {trial.speedup_lo:.3f}–{trial.speedup_hi:.3f})"
        f" vs bar {budget.min_speedup:.2f}x",
        f"- correct on {trial.shapes_passed}/{trial.shapes_total} shapes",
    ]
    if trial.error:
        lines.append(f"- note: {trial.error}")
    lines += ["", "| shape | baseline ms | speedup | 95% CI | rounds |", "|---|---|---|---|---|"]
    for row in trial.meta.get("per_shape", []):
        lines.append(
            f"| {tuple(row['shape'])} | {row['ms_baseline']:.4f} | "
            f"{row['speedup']:.3f}x | {row['lo']:.3f}–{row['hi']:.3f} | {row['rounds']} |"
        )
    lines.append("")
    lines.append(
        "The pooled interval is the claim; the per-shape rows show what carries it."
    )
    return "\n".join(lines) + "\n"
