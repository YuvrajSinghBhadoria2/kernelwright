# WHY: Launch geometry: Each thread handles 4 elements, setting num_warps to 8 to maximize occupancy.

import torch
import triton
import triton.language as tl

@triton.jit
def _silu_mul_kernel(G, U, O, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK * 4 + tl.arange(0, BLOCK) * 4
    mask = offs < n
    g = tl.load(G + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U + offs, mask=mask, other=0.0).to(tl.float32)
    g1, g2, g3, g4 = tl.split(g, 4)
    u1, u2, u3, u4 = tl.split(u, 4)
    o1 = g1 * tl.sigmoid(g1) * u1
    o2 = g2 * tl.sigmoid(g2) * u2
    o3 = g3 * tl.sigmoid(g3) * u3
    o4 = g4 * tl.sigmoid(g4) * u4
    o = tl.cat([o1, o2, o3, o4])
    tl.store(O + offs, o.to(O.dtype.element_ty), mask=mask)

def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    block = 1024
    _silu_mul_kernel[(triton.cdiv(n // 4, block),)](g, u, out, n, BLOCK=block)
    return out
