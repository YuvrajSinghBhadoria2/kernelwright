"""The gate: compile, check correctness, then decide whether a speedup is real."""

from __future__ import annotations

from typing import Any

from .executor import CompileError, Executor
from .stats import bootstrap_ci, decide, median, stable
from .types import Budget, Task, Trial


def _first_failure(
    executor: Executor, compiled: Any, task: Task, budget: Budget
) -> tuple[int, str, list[bool]]:
    """Return (shapes_passed, first error message, per-shape oks)."""
    passed = 0
    first = ""
    oks: list[bool] = []
    for case in task.cases:
        try:
            got = executor.outputs(compiled, task, case)
            want = executor.reference_outputs(task, case)
            ok, msg = executor.close_enough(got, want, case)
        except Exception as exc:  # noqa: BLE001
            ok, msg = False, f"{type(exc).__name__}: {exc}"
        oks.append(ok)
        if ok:
            passed += 1
        elif not first:
            first = msg
    return passed, first, oks


def _measure(
    executor: Executor,
    candidate: Any,
    baseline: Any,
    task: Task,
    budget: Budget,
    shapes_ok: list[bool],
) -> tuple[list[float], list[float], list[list[float]], list[list[float]]]:
    """Interleaved A/B rounds.

    Returns (pooled speedups, candidate_ms, baseline_ms per shape, speedups per
    shape). The per-shape series is what makes a pooled 1.5x honest: it shows
    whether the win is one shape carrying the rest.
    """
    speedups: list[float] = []
    cand_ms: list[float] = []
    base_ms: list[list[float]] = [[] for _ in task.cases]
    per_shape: list[list[float]] = [[] for _ in task.cases]
    for _ in range(budget.bench_rounds):
        for index, (case, ok) in enumerate(zip(task.cases, shapes_ok)):
            if not ok:
                continue
            t_c = executor.bench(candidate, task, case, budget.warmup_ms, budget.rep_ms)
            t_b = executor.bench(baseline, task, case, budget.warmup_ms, budget.rep_ms)
            cand_ms.append(t_c)
            base_ms[index].append(t_b)
            if t_c > 0:
                speedups.append(t_b / t_c)
                per_shape[index].append(t_b / t_c)
    return speedups, cand_ms, base_ms, per_shape


def run_trial(
    executor: Executor,
    task: Task,
    baseline: Any,
    src: str,
    generation: int,
    candidate: int,
    budget: Budget,
) -> Trial:
    trial = Trial(
        task_id=task.id,
        generation=generation,
        candidate=candidate,
        src=src,
        ok=False,
        error_kind="compile",
        shapes_total=len(task.cases),
    )

    try:
        compiled = executor.compile(src, task.entry)
    except CompileError as exc:
        trial.error = str(exc)
        return trial
    except Exception as exc:  # noqa: BLE001
        trial.error = f"{type(exc).__name__}: {exc}"
        return trial

    passed, first_error, shapes_ok = _first_failure(executor, compiled, task, budget)
    trial.shapes_passed = passed
    trial.meta["shape_ok"] = shapes_ok
    trial.meta["shapes"] = [list(c.shape) for c in task.cases]
    if passed == 0:
        trial.error_kind = "mismatch"
        trial.error = first_error or "no case produced a comparable output"
        return trial

    try:
        speedups, cand_ms, base_ms, per_shape = _measure(
            executor, compiled, baseline, task, budget, shapes_ok
        )
    except Exception as exc:  # noqa: BLE001
        trial.error_kind = "runtime"
        trial.error = f"{type(exc).__name__}: {exc}"
        return trial

    if not speedups:
        trial.error_kind = "runtime"
        trial.error = "no case could be timed"
        return trial

    passes, med, lo, hi = decide(speedups, budget.min_speedup, budget.require_ci, budget.seed)
    trial.speedup = med
    trial.speedup_lo = lo
    trial.speedup_hi = hi
    trial.ms_candidate = min(cand_ms) if cand_ms else 0.0
    all_base = [x for xs in base_ms for x in xs]
    trial.ms_baseline = min(all_base) if all_base else 0.0
    unstable = [
        list(task.cases[i].shape)
        for i, xs in enumerate(base_ms)
        if xs and not stable(xs)
    ]
    trial.meta["baseline_stable"] = not unstable
    trial.meta["unstable_shapes"] = unstable
    trial.meta["rounds"] = len(speedups)
    trial.meta["per_shape"] = [
        {
            "shape": list(task.cases[i].shape),
            "speedup": round(median(xs), 4) if xs else 0.0,
            "lo": round(bootstrap_ci(xs, seed=budget.seed)[0], 4) if xs else 0.0,
            "hi": round(bootstrap_ci(xs, seed=budget.seed)[1], 4) if xs else 0.0,
            "ms_baseline": round(median(base_ms[i]), 6) if base_ms[i] else 0.0,
            "rounds": len(xs),
        }
        for i, xs in enumerate(per_shape)
    ]

    full = passed == len(task.cases)
    if not full:
        trial.error_kind = "mismatch"
        trial.error = first_error or "wrong on some shapes"
        trial.ok = False
        return trial

    if not passes:
        trial.error_kind = "slow"
        trial.error = f"speedup {med:.3f} (95% CI {lo:.3f}-{hi:.3f}) < {budget.min_speedup}"
        trial.ok = False
        return trial

    trial.ok = True
    trial.error_kind = "ok"
    return trial
