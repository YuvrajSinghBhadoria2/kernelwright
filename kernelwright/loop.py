"""The loop: propose -> gate -> archive, with a checkpoint after every trial.

A Kaggle session dies at 12 hours whether or not the run is finished, so the
unit of durability is one trial. Everything is appended to ``trials.jsonl`` as
it happens; ``--resume`` replays that file and skips completed work.
"""

from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Callable, Sequence

from .archive import Archive
from .executor import CompileError, Executor
from .proposer import Proposer
from .types import Budget, Task, Trial
from .verify import run_trial


@dataclass
class RunSummary:
    trials: list[Trial]
    archive: Archive
    tasks: Sequence[Task]
    budget: Budget
    seconds: float
    executor_name: str
    proposer_name: str
    stopped_early: bool = False


def _key(trial: Trial) -> str:
    return f"{trial.task_id}:{trial.generation}:{trial.candidate}"


def candidate_path(out_dir: Path, task_id: str, generation: int, candidate: int) -> Path:
    """Where one candidate's source lives on disk.

    The log keeps the verdicts; this keeps the code. Together they make a run
    reproducible and let `--resume` rebuild the archive with real sources
    instead of placeholder ones.
    """
    return out_dir / "candidates" / task_id / f"g{generation:03d}c{candidate:03d}.py"


def load_done(out_dir: Path) -> tuple[set[str], list[Trial]]:
    path = out_dir / "trials.jsonl"
    done: set[str] = set()
    trials: list[Trial] = []
    if not path.exists():
        return done, trials
    for line in path.read_text().splitlines():
        if not line.strip():
            continue
        row = json.loads(line)
        done.add(f"{row['task_id']}:{row['generation']}:{row['candidate']}")
        src_path = candidate_path(out_dir, row["task_id"], row["generation"], row["candidate"])
        src = src_path.read_text() if src_path.exists() else ""
        trials.append(
            Trial(
                task_id=row["task_id"],
                generation=row["generation"],
                candidate=row["candidate"],
                src=src,
                ok=row["ok"],
                error_kind=row["error_kind"],
                error=row.get("error", ""),
                speedup=row["speedup"],
                speedup_lo=row["speedup_lo"],
                speedup_hi=row["speedup_hi"],
                ms_candidate=row["ms_candidate"],
                ms_baseline=row["ms_baseline"],
                shapes_passed=row["shapes_passed"],
                shapes_total=row["shapes_total"],
                meta=row.get("meta", {}),
            )
        )
    return done, trials


def run(
    tasks: Sequence[Task],
    executor: Executor,
    proposer: Proposer,
    budget: Budget,
    out_dir: Path,
    resume: bool = False,
    verbose: bool = True,
    on_trial: Callable[[Trial], None] | None = None,
) -> RunSummary:
    out_dir.mkdir(parents=True, exist_ok=True)
    log_path = out_dir / "trials.jsonl"

    done: set[str] = set()
    all_trials: list[Trial] = []
    archive = Archive()

    if resume:
        done, previous = load_done(out_dir)
        all_trials.extend(previous)
        for t in previous:
            archive.add(t)

    started = time.time()
    deadline = started + budget.max_minutes * 60 if budget.max_minutes > 0 else float("inf")
    stopped_early = False
    for task in tasks:
        if stopped_early:
            break
        try:
            baseline = executor.compile(task.baseline_src, task.entry)
        except CompileError as exc:
            if verbose:
                print(f"[skip] {task.id}: baseline does not compile: {exc}")
            continue

        history: list[Trial] = [t for t in all_trials if t.task_id == task.id]
        # A copy of the baseline - or of an earlier attempt - costs a full GPU
        # trial and teaches the loop nothing, so it never reaches the gate.
        seen: set[str] = {task.baseline_sha}
        seen.update(t.src_sha for t in history if t.src)

        for generation in range(budget.max_generations):
            if time.time() >= deadline:
                stopped_early = True
                break
            sources = proposer.propose(task, history, budget.candidates_per_generation, budget)
            if not sources:
                if verbose:
                    print(f"[{task.id}] proposer returned nothing at gen {generation}")
                break

            for index, src in enumerate(sources):
                if time.time() >= deadline:
                    stopped_early = True
                    break
                trial = Trial(
                    task_id=task.id,
                    generation=generation,
                    candidate=index,
                    src=src,
                    ok=False,
                    error_kind="compile",
                )
                if _key(trial) in done:
                    continue
                if trial.src_sha in seen:
                    if verbose:
                        print(
                            f"[{task.id} g{generation} c{index}] skip: "
                            f"identical to the baseline or an earlier attempt"
                        )
                    continue
                seen.add(trial.src_sha)

                trial = run_trial(executor, task, baseline, src, generation, index, budget)
                all_trials.append(trial)
                history.append(trial)
                archive.add(trial)

                with log_path.open("a") as fh:
                    fh.write(json.dumps(trial.to_dict()) + "\n")

                src_path = candidate_path(out_dir, task.id, generation, index)
                src_path.parent.mkdir(parents=True, exist_ok=True)
                src_path.write_text(src)

                if on_trial is not None:
                    try:
                        on_trial(trial)
                    except Exception as exc:  # noqa: BLE001
                        if verbose:
                            print(f"[warn] on_trial hook failed: {type(exc).__name__}: {exc}")

                if verbose:
                    verdict = "ACCEPT" if trial.ok else trial.error_kind
                    print(
                        f"[{task.id} g{generation} c{index}] {verdict} "
                        f"{trial.speedup:.3f}x "
                        f"({trial.speedup_lo:.3f}-{trial.speedup_hi:.3f}) "
                        f"correct={trial.shapes_passed}/{trial.shapes_total}"
                    )

            if stopped_early:
                break

    if stopped_early and verbose:
        print(f"[stop] wall-clock box of {budget.max_minutes:g} min reached")

    return RunSummary(
        trials=all_trials,
        archive=archive,
        tasks=tasks,
        budget=budget,
        seconds=time.time() - started,
        executor_name=getattr(executor, "name", "unknown"),
        proposer_name=getattr(proposer, "name", "unknown"),
        stopped_early=stopped_early,
    )
