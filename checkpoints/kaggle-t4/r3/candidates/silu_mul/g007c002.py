# WHY: Using autotuning to find optimal block sizes and warping strategies.

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": b}, num_warps=w)
        for b in (256, 512, 1024, 2048) for w in (4, 8)
    ],
    key=["n"],
)
@triton.jit
def _silu_mul_kernel(G, U, O, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    g = tl.load(G + offs, mask=mask, other=0.0)
    u = tl.load(U + offs, mask=mask, other=0.0)
    g_f32 = g.to(tl.float32)
    s_g_f32 = tl.sigmoid(g_f32)
    mul_result = s_g_f32 * u
    tl.store(O + offs, mul_result.to(O.dtype.element_ty), mask=mask)


def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    block = 1024
    _silu_mul_kernel[lambda meta: (triton.cdiv(n, meta["BLOCK"]),)](g, u, out, n)
    return out
