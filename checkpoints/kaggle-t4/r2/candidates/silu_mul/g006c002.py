# WHY: Memory traffic reduction by removing redundant elementwise multiplication

import torch
import triton
import triton.language as tl


@triton.jit
def _silu_mul_kernel(G, U, O, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    g = tl.load(G + offs, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    o = g * s * tl.load(U + offs, mask=mask, other=0.0)
    tl.store(O + offs, o.to(O.dtype.element_ty), mask=mask)


def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    block = 1024
    _silu_mul_kernel[(triton.cdiv(n, block),)](g, u, out, n, BLOCK=block)
    return out
