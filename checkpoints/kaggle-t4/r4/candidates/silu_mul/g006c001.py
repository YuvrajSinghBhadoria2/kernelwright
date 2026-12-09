import torch
import triton
import triton.language as tl

# WHY: Autotune the kernel to find the best configuration for different block sizes and number of warps
@triton.autotune(
    configs=[
        triton.Config({"BLOCK": b}, num_warps=w) 
        for b in (256, 512, 1024, 2048) 
        for w in (4, 8)
    ],
    key=["n"],
)
@triton.jit
def _silu_mul_kernel(G, U, O, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offsets = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offsets < n
    g = tl.load(G + offsets, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U + offsets, mask=mask, other=0.0).to(tl.float32)
    sig_g = tl.sigmoid(g)
    o = g * sig_g * u
    tl.store(O + offsets, o.to(O.dtype.element_ty), mask=mask)


def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    block = 1024  # Initial guess for the block size
    _silu_mul_kernel[(triton.cdiv(n, block),)](g, u, out, n)
    return out
