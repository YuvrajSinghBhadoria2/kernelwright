import torch
import triton
import triton.language as tl

@triton.jit
def _silu_mul_kernel(G, U, O, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    x = pid * BLOCK // 16
    x += tl.arange(0, min(BLOCK // 16, n >> 4)) * 16
    mask = x < n
    g = tl.load(G + x, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U + x, mask=mask, other=0.0).to(tl.float32)
    g2 = g * g
    h = g2 + 1.0
    s = 1.0 / (1.0 + h)
    o = g * s * u
    tl.store(O + x, o.to(O.dtype.element_ty), mask=mask)

def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    block = 1024
    num_warps = 8 if n > 2**22 else 4
    _silu_mul_kernel[(triton.cdiv(n, block),)](g, u, out, n, BLOCK=block)
    return out
