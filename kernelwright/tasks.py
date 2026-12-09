"""Load task definitions from disk."""

from __future__ import annotations

import json
from pathlib import Path

from .types import Case, Task


def load_tasks(tasks_dir: Path, only: list[str] | None = None) -> list[Task]:
    tasks: list[Task] = []
    for path in sorted(tasks_dir.glob("*.json")):
        spec = json.loads(path.read_text())
        if only and spec["id"] not in only:
            continue
        baseline_path = path.parent / spec["baseline"]
        tasks.append(
            Task(
                id=spec["id"],
                title=spec["title"],
                entry=spec["entry"],
                reference=spec.get("reference", spec["id"]),
                baseline_src=baseline_path.read_text(),
                cases=tuple(
                    Case(
                        shape=tuple(c["shape"]),
                        dtype=c.get("dtype", "float16"),
                        atol=c.get("atol", 1e-2),
                        rtol=c.get("rtol", 1e-2),
                    )
                    for c in spec["cases"]
                ),
                upstream=spec.get("upstream", ""),
            )
        )
    return tasks
