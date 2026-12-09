# WHY: Using autotune to find optimal configuration parameters for different block sizes and num_warps.

import torch
import triton
import triton.language as tl

@triton.autotune(
    configs=[triton.Config({"BLOCK": b}, num_warps=w)
             for b in (256, 512, 1024, 2048) for w in (4, 8)],
    key=["n"],
)
@triton.jit
def _silu_mul_kernel(G, U, O, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    g = tl.load(G + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U + offs, mask=mask, other=0.0).to(tl.float32)
    o = g * tl.sigmoid(g) * u
    tl.store(O + offs, o.to(O.dtype.element_ty), mask=mask)

def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    # Automatically determine the best kernel configuration based on autotuning
    _silu_mul_kernel[(triton.cdiv(n, BLOCK),)](g, u, out, n)
    return out
