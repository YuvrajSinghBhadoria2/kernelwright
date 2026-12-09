# WHY: Launch geometry optimization to handle 4-16 elements per thread, setting num_warps to 4.
import torch
import triton
import triton.language as tl

@triton.jit
def _silu_mul_kernel(G, U, O, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base = pid * BLOCK
    offsets = base + tl.arange(0, BLOCK)
    mask = offsets < n
    g = tl.load(G + offsets, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U + offsets, mask=mask, other=0.0).to(tl.float32)
    o = g * tl.sigmoid(g) * u
    tl.store(O + offsets, o.to(O.dtype.element_ty), mask=mask)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 512}, num_warps=4),
        triton.Config({"BLOCK": 1024}, num_warps=4),
        triton.Config({"BLOCK": 2048}, num_warps=4),
    ],
    key=["n"],
)
def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    block = 512  # Set a default value for block which will be overridden by autotuner
    _silu_mul_kernel[(triton.cdiv(n, block),)](g, u, out, n, BLOCK=block)
    return out
