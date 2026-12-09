import torch
import triton
import triton.language as tl

# WHY: Launch geometry optimization using triton.autotune to find the best configuration.

@triton.autotune(
    configs=[
        triton.Config({"BLOCK": b}, num_warps=w)
        for b in (256, 512, 1024, 2048) 
        for w in (4, 8)
    ],
    key=["n"],
)
@triton.jit
def _silu_mul_kernel(G, U, O, n):
    pid = tl.program_id(0)
    bid = tl.program_id(1)
    x = pid * BLOCK + bid * 1
    mask = x < n
    g = tl.load(G + x, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U + x, mask=mask, other=0.0).to(tl.float32)
    sgm = tl.exp(-tl.relu(-g)) / (1.0 + tl.exp(-g))
    o = g * sgm * u
    tl.store(O + x, o.to(O.dtype.element_ty), mask=mask)

def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    block = 256  # Using the best block size from autotune
    grid = (triton.cdiv(n, block), triton.cdiv(n, block * 1))
    _silu_mul_kernel[(grid,)](g, u, out, n)
    return out
