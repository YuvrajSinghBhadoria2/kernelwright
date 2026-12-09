import torch
import triton
import triton.language as tl

@triton.jit
def _silu_mul_kernel(G, U, O, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    off = pid * BLOCK + tl.arange(0, BLOCK)
    mask = off < n
    g = tl.load(G + off, mask=mask, other=0.0).to(tl.float32)
    h = 0.5 * (tl.exp(-g) + 1.0)
    u = tl.load(U + off, mask=mask, other=0.0)
    o = g * h * u
    tl.store(O + off, o.to(O.dtype.element_ty), mask=mask)

def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    block = 1024
    _silu_mul_kernel[(triton.cdiv(n, block),)](g, u, out, n, BLOCK=block)
    return out
