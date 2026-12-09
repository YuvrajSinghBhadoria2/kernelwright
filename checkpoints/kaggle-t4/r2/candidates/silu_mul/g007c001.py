# WHY: Using autotune to find the optimal block size and number of warps.

import torch
import triton
import triton.language as tl


@triton.jit
def _silu_mul_kernel(G, U, O, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK
    idx = base + tl.arange(0, BLOCK)
    mask = idx < n
    g = tl.load(G + idx, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U + idx, mask=mask, other=0.0).to(tl.float32)
    o = g * tl.sigmoid(g) * u
    tl.store(O + idx, o.to(O.dtype.element_ty), mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 1024}, num_warps=8),
        triton.Config({"BLOCK": 512}, num_warps=8),
        triton.Config({"BLOCK": 256}, num_warps=8),
        triton.Config({"BLOCK": 128}, num_warps=8),
    ],
    key=["n"],
)
def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    _silu_mul_kernel[(triton.cdiv(n, 1024),)](g, u, out, n, BLOCK=1024)
    return out
