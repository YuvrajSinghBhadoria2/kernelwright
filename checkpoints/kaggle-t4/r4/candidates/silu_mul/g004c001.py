import torch
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 256, "NUM_WARPS": 4}),
        triton.Config({"BLOCK": 256, "NUM_WARPS": 8}),
        triton.Config({"BLOCK": 512, "NUM_WARPS": 4}),
        triton.Config({"BLOCK": 512, "NUM_WARPS": 8}),
        triton.Config({"BLOCK": 1024, "NUM_WARPS": 4}),
        triton.Config({"BLOCK": 1024, "NUM_WARPS": 8})
    ],
    key=["n"],
)
@triton.jit
def _silu_mul_kernel(G, U, O, n, BLOCK: tl.constexpr, NUM_WARPS: tl.constexpr):
    pid = tl.program_id(0)
    x = pid * BLOCK + tl.arange(0, BLOCK)
    mask = x < n
    g = tl.load(G + x, mask=mask).to(tl.float32)
    u = tl.load(U + x, mask=mask).to(tl.float32)
    sig_g = tl.sigmoid(g)
    o = sig_g * g * u
    tl.store(O + x, o.to(O.dtype.element_ty), mask=mask)

def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    _silu_mul_kernel[(triton.cdiv(n, BLOCK),)](g, u, out, n, BLOCK=BLOCK, NUM_WARPS=NUM_WARPS)
    return out
