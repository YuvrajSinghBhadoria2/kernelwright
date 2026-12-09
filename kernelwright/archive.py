"""A Pareto archive over (speedup, shapes_passed).

The loop must not collapse onto one trick that wins at 4096 and is wrong at 17.
Keeping a frontier means a later generation can breed from a slower-but-correct
parent instead of a fast-but-fragile one.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from typing import Iterable

from .types import Trial


def _dominates(a: Trial, b: Trial) -> bool:
    """a dominates b when it is no worse on both axes and better on one."""
    ax, ay = a.speedup, a.shapes_passed
    bx, by = b.speedup, b.shapes_passed
    return (ax >= bx and ay >= by) and (ax > bx or ay > by)


@dataclass
class Archive:
    _by_task: dict[str, list[Trial]] = field(default_factory=dict)
    _seen: dict[str, set[str]] = field(default_factory=dict)

    def add(self, trial: Trial) -> bool:
        """Insert if not dominated. Returns True when the trial is on the frontier.

        Partial candidates (correct on some shapes, faster) are kept on purpose:
        they are useful parents, and ``best()`` never returns one.
        """
        if trial.shapes_passed < 1 or trial.speedup <= 0:
            return False
        seen = self._seen.setdefault(trial.task_id, set())
        # Resumed trials can carry no source; key those by identity so two
        # different rejections do not collapse into one archive entry.
        key = trial.src_sha if trial.src else f"#{trial.generation}:{trial.candidate}"
        if key in seen:
            return False
        seen.add(key)

        current = self._by_task.setdefault(trial.task_id, [])
        if any(_dominates(other, trial) for other in current):
            return False
        current[:] = [other for other in current if not _dominates(trial, other)]
        current.append(trial)
        current.sort(key=lambda t: (-t.speedup, -t.shapes_passed))
        return True

    def frontier(self, task_id: str) -> list[Trial]:
        return list(self._by_task.get(task_id, []))

    def best(self, task_id: str) -> Trial | None:
        front = self.frontier(task_id)
        if not front:
            return None
        # Prefer the fastest candidate that is correct everywhere.
        full = [t for t in front if t.shapes_total and t.shapes_passed == t.shapes_total]
        return max(full or front, key=lambda t: (t.speedup, t.shapes_passed))

    def extend(self, trials: Iterable[Trial]) -> int:
        return sum(1 for t in trials if self.add(t))

    def to_dict(self) -> dict[str, list[dict]]:
        return {task: [t.to_dict() for t in front] for task, front in self._by_task.items()}
