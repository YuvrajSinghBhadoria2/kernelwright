import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": b, "NUM_WARPS": w}, num_warps=w)
        for b in [256, 512, 1024]
        for w in [4, 8]
    ],
    key=["n"],
)
@triton.jit
def _silu_mul_kernel(G, U, O, n, BLOCK: tl.constexpr, NUM_WARPS: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offset < n
    g = tl.load(G + offset, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U + offset, mask=mask, other=0.0).to(tl.float32)
    s_g = tl.sigmoid(g)
    o = g * s_g * u
    tl.store(O + offset, o.to(O.dtype.element_ty), mask=mask)


def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    block = 256  # Default block size, will be overridden by autotune
    _silu_mul_kernel[(triton.cdiv(n, block),)](g, u, out, n)
    return out
