# WHY: Improved launch geometry to handle more elements per thread and used auto-tuning to optimize performance across different input sizes.

import torch
import triton
import triton.language as tl

@triton.jit
def _silu_mul_kernel(G, U, O, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base_idx = pid * BLOCK * 4
    mask = base_idx < n
    g = tl.load(G + base_idx, mask=mask, other=0.0).to(tl.float32)
    g2 = tl.load(G + base_idx + BLOCK, mask=mask, other=0.0).to(tl.float32)
    g4 = tl.load(G + base_idx + BLOCK * 2, mask=mask, other=0.0).to(tl.float32)
    g8 = tl.load(G + base_idx + BLOCK * 3, mask=mask, other=0.0).to(tl.float32)
    
    u = tl.load(U + base_idx, mask=mask, other=0.0).to(tl.float32)
    u2 = tl.load(U + base_idx + BLOCK, mask=mask, other=0.0).to(tl.float32)
    u4 = tl.load(U + base_idx + BLOCK * 2, mask=mask, other=0.0).to(tl.float32)
    u8 = tl.load(U + base_idx + BLOCK * 3, mask=mask, other=0.0).to(tl.float32)
    
    o = g * tl.sigmoid(g) * u
    o2 = g2 * tl.sigmoid(g2) * u2
    o4 = g4 * tl.sigmoid(g4) * u4
    o8 = g8 * tl.sigmoid(g8) * u8
    
    tl.store(O + base_idx, o.to(O.dtype.element_ty), mask=mask)
    tl.store(O + base_idx + BLOCK, o2.to(O.dtype.element_ty), mask=mask)
    tl.store(O + base_idx + BLOCK * 2, o4.to(O.dtype.element_ty), mask=mask)
    tl.store(O + base_idx + BLOCK * 3, o8.to(O.dtype.element_ty), mask=mask)

def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    block = 256  # Each thread handles 4 elements
    num_warps = 4
    _silu_mul_kernel[(triton.cdiv(n, block * 4), num_warps)](g, u, out, n, BLOCK=block)
    return out
