"""Is the baseline itself usable? Answer that before spending GPU hours.

A run is only as meaningful as the kernel it improves on. If a baseline does
not compile, is numerically wrong, or times so noisily that two identical
measurements differ, then every candidate against it will be judged against
garbage. `kernelwright smoke` checks exactly those three things, cheaply, and
prints a table a human can act on (`--only` the tasks that pass).
"""

from __future__ import annotations

from dataclasses import dataclass, field

from .executor import CompileError, Executor
from .stats import median, stable
from .types import Budget, Task
from .verify import _first_failure


@dataclass
class SmokeRow:
    task_id: str
    compiles: bool = False
    shapes_passed: int = 0
    shapes_total: int = 0
    stable: bool = False
    ms: float = 0.0
    errors: list[str] = field(default_factory=list)

    @property
    def ok(self) -> bool:
        return (
            self.compiles
            and self.shapes_total > 0
            and self.shapes_passed == self.shapes_total
            and self.stable
        )


def check(executor: Executor, task: Task, budget: Budget) -> SmokeRow:
    row = SmokeRow(task_id=task.id, shapes_total=len(task.cases))
    try:
        compiled = executor.compile(task.baseline_src, task.entry)
    except CompileError as exc:
        row.errors.append(f"compile: {exc}")
        return row
    except Exception as exc:  # noqa: BLE001
        row.errors.append(f"compile: {type(exc).__name__}: {exc}")
        return row
    row.compiles = True

    passed, first_error, _ = _first_failure(executor, compiled, task, budget)
    row.shapes_passed = passed
    if first_error:
        row.errors.append(f"correctness: {first_error}")

    # Stability is per shape: mixing a 0.008 ms row with a 1.3 ms row and calling
    # the IQR "noise" would condemn every task with mixed shapes.
    reps = max(3, budget.bench_rounds)
    per_case: list[float] = []
    unstable: list[tuple[int, ...]] = []
    for case in task.cases:
        samples: list[float] = []
        for _ in range(reps):
            try:
                samples.append(executor.bench(compiled, task, case, budget.warmup_ms, budget.rep_ms))
            except Exception as exc:  # noqa: BLE001
                row.errors.append(f"bench {tuple(case.shape)}: {type(exc).__name__}: {exc}")
                break
        if not samples:
            continue
        per_case.append(median(samples))
        if not stable(samples):
            unstable.append(tuple(case.shape))

    if per_case:
        row.ms = max(per_case)
        row.stable = not unstable
        if unstable:
            row.errors.append(
                f"timings drift beyond 10% on {unstable}; a speedup measured there is noise"
            )
    return row


def run(executor: Executor, tasks: list[Task], budget: Budget) -> list[SmokeRow]:
    return [check(executor, task, budget) for task in tasks]


def to_markdown(rows: list[SmokeRow]) -> str:
    lines = ["| task | compiles | correct | timing | ms | note |", "|---|---|---|---|---|---|"]
    for r in rows:
        lines.append(
            f"| {r.task_id} | {'yes' if r.compiles else 'NO'} | "
            f"{r.shapes_passed}/{r.shapes_total} | "
            f"{'stable' if r.stable else 'NOISY'} | {r.ms:.4f} | "
            f"{(r.errors[0][:90] if r.errors else '')} |"
        )
    return "\n".join(lines)
