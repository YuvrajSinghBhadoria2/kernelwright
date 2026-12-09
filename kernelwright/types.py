"""Core value types for the kernelwright loop."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any, Literal

ErrorKind = Literal["compile", "runtime", "mismatch", "nan", "slow", "ok"]


def sha(text: str) -> str:
    return hashlib.sha256(text.encode("utf-8")).hexdigest()[:12]


@dataclass(frozen=True)
class Case:
    """One (shape, dtype) the kernel must be correct and fast on."""

    shape: tuple[int, ...]
    dtype: str = "float16"
    atol: float = 1e-2
    rtol: float = 1e-2


@dataclass(frozen=True)
class Task:
    """A kernel to improve, plus the harness needed to judge it."""

    id: str
    title: str
    entry: str
    reference: str
    baseline_src: str
    cases: tuple[Case, ...]
    upstream: str = ""

    @property
    def baseline_sha(self) -> str:
        return sha(self.baseline_src)


@dataclass
class Trial:
    """The outcome of compiling, checking and timing one candidate."""

    task_id: str
    generation: int
    candidate: int
    src: str
    ok: bool
    error_kind: ErrorKind
    error: str = ""
    speedup: float = 0.0
    speedup_lo: float = 0.0
    speedup_hi: float = 0.0
    ms_candidate: float = 0.0
    ms_baseline: float = 0.0
    shapes_passed: int = 0
    shapes_total: int = 0
    meta: dict[str, Any] = field(default_factory=dict)

    @property
    def src_sha(self) -> str:
        return sha(self.src)

    def to_dict(self) -> dict[str, Any]:
        d = {
            "task_id": self.task_id,
            "generation": self.generation,
            "candidate": self.candidate,
            "src_sha": self.src_sha,
            "ok": self.ok,
            "error_kind": self.error_kind,
            "error": self.error[:2000],
            "speedup": round(self.speedup, 4),
            "speedup_lo": round(self.speedup_lo, 4),
            "speedup_hi": round(self.speedup_hi, 4),
            "ms_candidate": round(self.ms_candidate, 6),
            "ms_baseline": round(self.ms_baseline, 6),
            "shapes_passed": self.shapes_passed,
            "shapes_total": self.shapes_total,
            "meta": self.meta,
        }
        return d


@dataclass(frozen=True)
class Budget:
    """Everything that bounds a run. Kept explicit so a run is reproducible."""

    max_generations: int = 3
    candidates_per_generation: int = 4
    bench_rounds: int = 5
    warmup_ms: int = 25
    rep_ms: int = 100
    min_speedup: float = 1.05
    require_ci: bool = True
    seed: int = 0
    # Wall-clock box. A Kaggle session dies at 12 h with no warning, so the loop
    # stops starting new trials well before that and still writes a report.
    # 0 means unlimited.
    max_minutes: float = 0.0
