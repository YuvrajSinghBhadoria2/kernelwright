"""Per-task I/O specs and torch references.

A task id maps to exactly one :class:`Spec`, so a task JSON never has to carry
executable reference code and a kernel's call signature is defined in one place.
Torch is imported inside the functions: the search loop itself stays CPU-pure.
"""

from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Callable

from .types import Case


@dataclass(frozen=True)
class Spec:
    make_inputs: Callable[[tuple[int, ...], str, str], tuple[Any, ...]]
    ref: Callable[[tuple[Any, ...]], Any]
    call: Callable[[Any, tuple[Any, ...]], Any]


def _torch():
    import torch

    return torch


def _dtype(name: str):
    return {"float16": _torch().float16, "float32": _torch().float32}[name]


# --- rmsnorm ---------------------------------------------------------------


def _rmsnorm_inputs(shape, dtype, device):
    t = _torch()
    rows, n = shape
    x = t.randn((rows, n), device=device, dtype=_dtype(dtype))
    w = t.randn((n,), device=device, dtype=_dtype(dtype))
    return (x, w)


def _rmsnorm_ref(args):
    x, w = args
    xf = x.float()
    rstd = _torch().rsqrt(xf.pow(2).mean(dim=-1, keepdim=True) + 1e-6)
    return (xf * rstd * w.float()).to(x.dtype)


def _rmsnorm_call(fn, args):
    x, w = args
    return fn(x, w, 1e-6)


# --- silu * mul ------------------------------------------------------------


def _silu_mul_inputs(shape, dtype, device):
    t = _torch()
    (n,) = shape
    g = t.randn((n,), device=device, dtype=_dtype(dtype))
    u = t.randn((n,), device=device, dtype=_dtype(dtype))
    return (g, u)


def _silu_mul_ref(args):
    g, u = args
    gf, uf = g.float(), u.float()
    return (gf * _torch().sigmoid(gf) * uf).to(g.dtype)


def _silu_mul_call(fn, args):
    g, u = args
    return fn(g, u)


# --- row softmax -----------------------------------------------------------


def _softmax_inputs(shape, dtype, device):
    rows, n = shape
    return (_torch().randn((rows, n), device=device, dtype=_dtype(dtype)),)


def _softmax_ref(args):
    (x,) = args
    return _torch().softmax(x.float(), dim=-1).to(x.dtype)


def _softmax_call(fn, args):
    (x,) = args
    return fn(x)


_SPECS: dict[str, Spec] = {
    "rmsnorm": Spec(_rmsnorm_inputs, _rmsnorm_ref, _rmsnorm_call),
    "silu_mul": Spec(_silu_mul_inputs, _silu_mul_ref, _silu_mul_call),
    "softmax_rows": Spec(_softmax_inputs, _softmax_ref, _softmax_call),
}


def get_inputs(task_id: str, case: Case, device: str, cache: dict[tuple, tuple]) -> tuple:
    """The one place inputs are made, so every consumer sees the same tensors.

    Correctness is a comparison: `outputs()` and `reference_outputs()` must run
    on identical data. Making fresh random inputs per call silently makes every
    candidate wrong, which looks exactly like a bad proposer.
    """
    key = (task_id, tuple(case.shape), case.dtype, device)
    if key not in cache:
        cache[key] = get(task_id).make_inputs(tuple(case.shape), case.dtype, device)
    return cache[key]


def get(task_id: str) -> Spec:
    try:
        return _SPECS[task_id]
    except KeyError:
        raise KeyError(f"no reference spec for task {task_id!r}; add one to references.py") from None


def available() -> list[str]:
    return sorted(_SPECS)
