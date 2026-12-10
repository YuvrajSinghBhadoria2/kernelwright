"""Prove the false-pass guard with a kernel that is wrong the way it catches.

The r4 artifact could not settle this. On the T4 its autotuner picked a block
that covered the whole tensor, so the kernel was correct and fast that day and
the gate rejected it on the pooled median. A guard proven by an artifact that
happened to behave is not proven at all.

So this runs one deliberately empty kernel through the same trial code twice:

    guarded    allocations are NaN-filled before the candidate runs (what ships)
    unguarded  the allocator's recycled memory (what r4 exploited)

The empty kernel allocates its output and writes nothing. Under the guard the
comparison sees NaN and rejects it. Without the guard it can inherit the
baseline's answer from a recycled block — the exact false pass — and the trial
will accept a kernel that did no work.

The verdict that matters is the guarded arm: it must be a rejection on every
shape, independent of what the allocator does. The unguarded arm is the control,
recorded as measured, not as predicted.
"""

from __future__ import annotations

from contextlib import contextmanager, nullcontext
from dataclasses import asdict, dataclass

from .types import Budget, Task

EMPTY_WRITE = '''
import torch


def {entry}(*args, **kwargs):
    """Allocate the tensor the harness will read, then write nothing."""
    return torch.empty_like(args[0])
'''


@dataclass
class Arm:
    name: str
    accepted: bool
    shapes_passed: int
    shapes_total: int
    reason: str


@contextmanager
def unguarded():
    """Disable allocation poisoning for the duration of a trial."""
    from . import executor as executor_mod

    @contextmanager
    def noop(*args, **kwargs):
        yield

    original = executor_mod.poisoned_allocation
    executor_mod.poisoned_allocation = noop
    try:
        yield
    finally:
        executor_mod.poisoned_allocation = original


def check(executor, task: Task, budget: Budget) -> dict:
    """Run the empty kernel guarded and unguarded; return both arms as data."""
    from .verify import run_trial

    src = EMPTY_WRITE.format(entry=task.entry)
    baseline = executor.compile(task.baseline_src, task.entry)
    arms: dict[str, Arm] = {}
    # Unguarded first, on purpose. The guarded arm fills blocks with NaN and
    # frees them; if it ran first the control would inherit those blocks and
    # look safer than the allocator really is. The control has to see the pool
    # the harness leaves behind, which is what r4 exploited.
    for name, ctx in (("unguarded", unguarded()), ("guarded", nullcontext())):
        with ctx:
            trial = run_trial(executor, task, baseline, src, 0, 0, budget)
        arms[name] = Arm(
            name=name,
            accepted=trial.ok,
            shapes_passed=trial.shapes_passed,
            shapes_total=trial.shapes_total,
            reason=trial.error.splitlines()[0][:120] if trial.error else "",
        )
    guarded = arms["guarded"]
    return {
        "task_id": task.id,
        # The guard's job is correctness: the empty kernel must fail on some
        # shape because its unwritten output is NaN, not merely be too slow.
        "holds": guarded.shapes_passed < guarded.shapes_total,
        # Report the claim first, the control second, whatever the run order.
        "arms": [asdict(arms[n]) for n in ("guarded", "unguarded")],
    }


def to_markdown(report: dict) -> str:
    arms = report["arms"]
    lines = [
        f"# guard: {report['task_id']}",
        "",
        "A kernel that allocates its output and writes nothing, run through the "
        "same trial code twice.",
        "",
        "| arm | correctness | verdict |",
        "|---|---|---|",
    ]
    for arm in arms:
        verdict = "ACCEPTED" if arm["accepted"] else f"rejected: {arm['reason']}"
        # A torch mismatch message can carry the table's pipe character.
        verdict = verdict.replace("|", "\\|")
        lines.append(
            f"| {arm['name']} | {arm['shapes_passed']}/{arm['shapes_total']} shapes | {verdict} |"
        )
    lines += [
        "",
        "The guarded arm is the claim: an empty kernel is rejected because the "
        "output it never wrote is NaN, not because the allocator happened to "
        "recycle the wrong block. The unguarded arm is what the old harness did "
        "on this machine, recorded as measured.",
        "",
    ]
    return "\n".join(lines)
