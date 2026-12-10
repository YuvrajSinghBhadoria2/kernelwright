"""Executors: the only place that touches a GPU.

The loop never imports torch. It talks to an :class:`Executor`, which is why
the whole search can be exercised on a CPU with :class:`FakeExecutor` and the
same code runs unchanged on Kaggle's T4s with :class:`TritonExecutor`.
"""

from __future__ import annotations

import importlib.util
import sys
import tempfile
import traceback
from contextlib import contextmanager
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Protocol

from .types import Case, Task, sha


class CompileError(RuntimeError):
    pass


@dataclass
class Compiled:
    src: str
    fn: Any


class Executor(Protocol):
    name: str

    def compile(self, src: str, entry: str) -> Compiled: ...

    def outputs(self, compiled: Compiled, task: Task, case: Case) -> list[Any]: ...

    def reference_outputs(self, task: Task, case: Case) -> list[Any]: ...

    def bench(self, compiled: Compiled, task: Task, case: Case, warmup_ms: int, rep_ms: int) -> float: ...

    def close_enough(self, got: list[Any], want: list[Any], case: Case) -> tuple[bool, str]: ...


# ---------------------------------------------------------------------------
# CPU executor used by the tests and by `--dry-run`
# ---------------------------------------------------------------------------


class FakeExecutor:
    """Deterministic stand-in with no torch, no CUDA, no Triton.

    Candidate source is read for two markers so tests can script outcomes:

    * ``# WRONG``  -> correct shape, wrong values (mismatch path)
    * ``# SPEED=x`` -> claims speedup x over the baseline
    """

    name = "fake"
    baseline_ms = 1.0

    def __init__(self) -> None:
        self._compiled = 0

    def compile(self, src: str, entry: str) -> Compiled:
        if "SYNTAX_ERROR" in src:
            raise CompileError("SyntaxError: invalid syntax (scripted)")
        self._compiled += 1
        return Compiled(src=src, fn=entry)

    def _values(self, task: Task, case: Case, bad: bool) -> list[float]:
        n = max(1, case.shape[-1] if case.shape else 1)
        base = float(len(task.id))
        return [base + (0.0 if not bad else 1.0)] * min(n, 8)

    def outputs(self, compiled: Compiled, task: Task, case: Case) -> list[float]:
        return self._values(task, case, bad="# WRONG" in compiled.src)

    def reference_outputs(self, task: Task, case: Case) -> list[float]:
        return self._values(task, case, bad=False)

    def bench(self, compiled: Compiled, task: Task, case: Case, warmup_ms: int, rep_ms: int) -> float:
        speed = 1.0
        for token in compiled.src.split():
            if token.startswith("SPEED="):
                try:
                    speed = float(token.split("=", 1)[1])
                except ValueError:
                    pass
        return self.baseline_ms / max(speed, 1e-6)

    def close_enough(self, got: list[Any], want: list[Any], case: Case) -> tuple[bool, str]:
        if len(got) != len(want):
            return False, f"length {len(got)} != {len(want)}"
        for i, (g, w) in enumerate(zip(got, want)):
            if abs(float(g) - float(w)) > case.atol + case.rtol * abs(float(w)):
                return False, f"index {i}: {g} != {w}"
        return True, ""


# ---------------------------------------------------------------------------
# Real executor: torch + Triton, imported lazily
# ---------------------------------------------------------------------------


def import_source(src: str, entry: str, directory: Path | None = None) -> Any:
    """Import `src` from a real .py file and return the attribute `entry`.

    Triton's ``@jit`` reads the decorator's source back off disk, so a candidate
    exec'd from a string raises
    ``ValueError: @jit functions should be defined in a Python file``. Writing it
    out also gives tracebacks real file names and line numbers, which is exactly
    the feedback the next prompt needs.
    """
    directory = directory or (Path(tempfile.gettempdir()) / "kernelwright-candidates")
    directory.mkdir(parents=True, exist_ok=True)
    key = sha(src)
    path = directory / f"cand_{key}.py"
    if not path.exists():
        path.write_text(src)

    name = f"kernelwright_cand_{key}"
    try:
        spec = importlib.util.spec_from_file_location(name, path)
        if spec is None or spec.loader is None:
            raise ImportError(f"cannot import {path}")
        module = importlib.util.module_from_spec(spec)
        sys.modules[name] = module
        spec.loader.exec_module(module)
    except Exception as exc:  # noqa: BLE001 - report, never crash the loop
        sys.modules.pop(name, None)
        raise CompileError(f"{type(exc).__name__}: {exc}") from exc

    fn = getattr(module, entry, None)
    if fn is None:
        raise CompileError(f"entry point {entry!r} not defined in {path.name}")
    return fn


@contextmanager
def poisoned_allocation(torch_mod: Any):
    """Make every buffer a candidate allocates start as NaN.

    The first version of this guard pre-filled free blocks and trusted the
    caching allocator to hand them to the candidate. On a T4 it did not: the
    r4 audit re-scored the quarter-coverage kernel at 3.01x with a passing
    correctness check, because ``torch.empty_like`` returned memory that still
    held the baseline's correct answer.

    Poisoning the allocation itself removes the allocator from the argument. A
    candidate that writes every element it is compared on overwrites the NaN;
    one that leaves a hole cannot be compared as correct.
    """
    saved: dict[str, Any] = {}

    def wrap(fn):
        def inner(*args, **kwargs):
            out = fn(*args, **kwargs)
            try:
                if out.is_floating_point():
                    out.fill_(float("nan"))
                else:
                    out.fill_(0)
            except Exception:  # noqa: BLE001 - exotic tensor types are not ours to police
                pass
            return out

        return inner

    for name in ("empty", "empty_like", "empty_strided"):
        if hasattr(torch_mod, name):
            saved[name] = getattr(torch_mod, name)
            setattr(torch_mod, name, wrap(saved[name]))
    try:
        yield torch_mod
    finally:
        for name, fn in saved.items():
            setattr(torch_mod, name, fn)


class TritonExecutor:
    """Runs candidate kernels on the local CUDA device."""

    name = "triton"

    def __init__(self, device: str = "cuda", workdir: Path | None = None) -> None:
        import torch  # noqa: F401  (fail fast if torch is missing)
        import triton  # noqa: F401

        self.device = device
        self.workdir = workdir
        self._inputs: dict[tuple, tuple] = {}

    def _torch(self):
        import torch

        return torch

    def compile(self, src: str, entry: str) -> Compiled:
        return Compiled(src=src, fn=import_source(src, entry, self.workdir))

    def inputs(self, task: Task, case: Case):
        from . import references

        return references.get_inputs(task.id, case, self.device, self._inputs)

    def outputs(self, compiled: Compiled, task: Task, case: Case) -> list[Any]:
        from . import references

        spec = references.get(task.id)
        args = self.inputs(task, case)
        with poisoned_allocation(self._torch()):
            return [spec.call(compiled.fn, args)]

    def reference_outputs(self, task: Task, case: Case) -> list[Any]:
        from . import references

        spec = references.get(task.id)
        return [spec.ref(self.inputs(task, case))]

    def bench(self, compiled: Compiled, task: Task, case: Case, warmup_ms: int, rep_ms: int) -> float:
        import triton

        from . import references

        spec = references.get(task.id)
        args = self.inputs(task, case)
        fn = compiled.fn
        return float(
            triton.testing.do_bench(
                lambda: spec.call(fn, args),
                warmup=warmup_ms,
                rep=rep_ms,
                return_mode="median",
            )
        )

    def close_enough(self, got: list[Any], want: list[Any], case: Case) -> tuple[bool, str]:
        torch = self._torch()
        g, w = got[0], want[0]
        if not torch.isfinite(g.float()).all():
            return False, "non-finite output"
        try:
            torch.testing.assert_close(g.float(), w.float(), atol=case.atol, rtol=case.rtol)
        except AssertionError as exc:
            # The headline is always "Tensor-likes are not close!"; the next few
            # lines carry the magnitudes the next prompt needs.
            lines = [ln.strip() for ln in str(exc).splitlines() if ln.strip()]
            return False, " | ".join(lines[1:5])[:300] or "values differ"
        return True, ""


def describe_exception(exc: BaseException) -> str:
    tb = traceback.format_exception_only(type(exc), exc)
    return "".join(tb).strip()
