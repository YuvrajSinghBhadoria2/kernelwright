# WHY: Using autotuning to find the optimal block size and warp configuration for the T4 GPU.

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
    row_offs = pid // (BLOCK * 4)
    col_offs = pid % (BLOCK * 4)
    row = row_offs * BLOCK + tl.arange(0, BLOCK)
    col = col_offs * 4 + tl.arange(0, 4)
    mask_row = row < n
    mask_col = col < n
    g = tl.load(G + row[:, None] + col[None, :], mask=tl.bitwise_and(mask_row[:, None], mask_col[None, :]), other=0.0).to(tl.float32)
    u = tl.load(U + row[:, None] + col[None, :], mask=tl.bitwise_and(mask_row[:, None], mask_col[None, :]), other=0.0).to(tl.float32)
    o = g * tl.sigmoid(g) * u
    tl.store(O + row[:, None] + col[None, :], o.to(O.dtype.element_ty), mask=tl.bitwise_and(mask_row[:, None], mask_col[None, :]))

def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    block = 256  # Example block size, will be tuned
    _silu_mul_kernel[(triton.cdiv(n, block * 4),)](g, u, out, n)
    return out
