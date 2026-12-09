import torch
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 256, "NUM_WARPS": 4}, num_warps=4),
        triton.Config({"BLOCK": 256, "NUM_WARPS": 8}, num_warps=8),
        triton.Config({"BLOCK": 512, "NUM_WARPS": 4}, num_warps=4),
        triton.Config({"BLOCK": 512, "NUM_WARPS": 8}, num_warps=8),
        triton.Config({"BLOCK": 1024, "NUM_WARPS": 4}, num_warps=4),
        triton.Config({"BLOCK": 1024, "NUM_WARPS": 8}, num_warps=8),
        triton.Config({"BLOCK": 2048, "NUM_WARPS": 4}, num_warps=4),
        triton.Config({"BLOCK": 2048, "NUM_WARPS": 8}, num_warps=8),
    ],
    key=["n"],
)
@triton.jit
def _silu_mul_kernel(G, U, O, n, BLOCK: tl.constexpr, NUM_WARPS: tl.constexpr):
    pid = tl.program_id(0)
    offs = pid * BLOCK + tl.arange(0, BLOCK)
    mask = offs < n
    g = tl.load(G + offs, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U + offs, mask=mask, other=0.0).to(tl.float32)
    o = g * tl.sigmoid(g) * u
    tl.store(O + offs, o.to(O.dtype.element_ty), mask=mask)

def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    _silu_mul_kernel[lambda meta: (triton.cdiv(n, meta["BLOCK"]),)](g, u, out, n)
    return out
