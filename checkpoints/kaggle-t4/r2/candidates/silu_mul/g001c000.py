# WHY: Launch geometry optimization to handle 8 elements per thread, setting num_warps to 4.

import torch
import triton
import triton.language as tl

@triton.jit
def _silu_mul_kernel(G, U, O, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    x = pid * BLOCK * 8 + tl.arange(0, BLOCK * 8)
    m = x < n
    g = tl.load(G + x, mask=m, other=0.0).to(tl.float32)
    u = tl.load(U + x, mask=m, other=0.0).to(tl.float32)
    t1 = g * tl.sigmoid(g)
    t2 = t1 * u
    tl.store(O + x, t2.to(O.dtype.element_ty), mask=m)


def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    block = 128
    cfg = [
        triton.Config({"BLOCK": 1}, num_warps=4),
        triton.Config({"BLOCK": 2}, num_warps=4),
        triton.Config({"BLOCK": 4}, num_warps=4),
        triton.Config({"BLOCK": 8}, num_warps=4),
        triton.Config({"BLOCK": 16}, num_warps=4),
    ]
    _silu_mul_kernel[triton.autojit(cfg, key=["n"])(triton.grid(triton.cdiv(n, BLOCK * 8)))](g, u, out, n, BLOCK=block)
    return out
