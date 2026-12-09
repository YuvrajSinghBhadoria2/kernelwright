import torch
import triton
import triton.language as tl


@triton.jit
def _silu_mul_kernel(G, U, O, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row_offs = pid // (BLOCK // 4)
    col_offs = pid % (BLOCK // 4)
    offs = row_offs * BLOCK + col_offs * 4 + tl.arange(0, 4)
    mask = offs < n
    g = tl.load(G + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U + offs, mask=mask, other=0.0).to(tl.float32)
    g_sigmoid = tl.sigmoid(g)
    o = g * g_sigmoid * u
    tl.store(O + offs, o.to(O.dtype.element_ty), mask=mask)


def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    block = 2048
    num_warps = 4
    grid = (triton.cdiv(n, block), num_warps)
    _silu_mul_kernel[grid](g, u, out, n, BLOCK=block)
    return out
