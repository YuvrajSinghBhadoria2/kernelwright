# WHY: Autotuning to find optimal BLOCK size for better memory bandwidth utilization.

import torch
import triton
import triton.language as tl


@triton.jit
def _silu_mul_kernel(G, U, O, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    g = tl.load(G + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U + offs, mask=mask, other=0.0).to(tl.float32)
    sigmoid_g = tl.sigmoid(g)
    o = g * sigmoid_g * u
    tl.store(O + offs, o.to(O.dtype.element_ty), mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 512}, num_warps=4),
        triton.Config({"BLOCK": 1024}, num_warps=4),
        triton.Config({"BLOCK": 2048}, num_warps=4),
        triton.Config({"BLOCK": 4096}, num_warps=4),
    ],
    key=["n"],
)
def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    block = 512  # Initial guess, will be tuned
    _silu_mul_kernel[(triton.cdiv(n, block),)](g, u, out, n, BLOCK=block)
    return out
