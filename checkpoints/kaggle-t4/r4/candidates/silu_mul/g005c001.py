import torch
import triton
import triton.language as tl

# WHY: Launch geometry optimization - size BLOCK to handle 4-16 elements per thread, set num_warps to 8. This should improve memory bandwidth utilization and overall performance.

@triton.autotune(
    configs=[triton.Config({"BLOCK": b}, num_warps=8)
             for b in (256, 512, 1024, 2048)],
    key=["n"],
)
@triton.jit
def _silu_mul_kernel_fast(G, U, O, n, BLOCK: tl.constexpr):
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
    block = 1024
    _silu_mul_kernel_fast[lambda meta: (triton.cdiv(n, meta["BLOCK"]),)](g, u, out, n)
    return out
