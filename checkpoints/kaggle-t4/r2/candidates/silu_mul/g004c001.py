# WHY: Memory traffic reduction by removing an unnecessary fp32 upcast

import torch
import triton
import triton.language as tl

@triton.jit
def _silu_mul_kernel(G, U, O, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    x = pid * BLOCK + tl.arange(0, BLOCK)
    m = x < n
    g = G[x] if m else 0.0
    u = U[x] if m else 0.0
    o = g * tl.sigmoid(g) * u
    tl.store(O + x, o, mask=m)

def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    block = 512
    _silu_mul_kernel[(triton.cdiv(n, block),)](g, u, out, n, BLOCK=block)
    return out
