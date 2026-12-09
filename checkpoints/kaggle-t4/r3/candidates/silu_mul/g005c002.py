import torch
import triton
import triton.language as tl

# WHY: autotune to find the optimal block size
@triton.autotune(
    configs=[
        triton.Config({"BLOCK": b}, num_warps=w) 
        for b in (256, 512, 1024, 2048) for w in (4, 8)
    ],
    key=["n"],
)
@triton.jit
def _silu_mul_kernel_fast(G, U, O, n):
    pid = tl.program_id(0)
    row = pid // 4
    col = pid % 4
    base = row * 4 * col
    offsets = base + tl.arange(0, 4)
    valid_mask = offsets < n
    g = tl.load(G + offsets, mask=valid_mask, other=0.0).to(tl.float32)
    u = tl.load(U + offsets, mask=valid_mask, other=0.0).to(tl.float32)
    o = g * tl.sigmoid(g) * u
    tl.store(O + offsets, o.to(O.dtype.element_ty), mask=valid_mask)

def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    block = 1024
    # Using lambda to capture dynamic config during autotuning
    _silu_mul_kernel_fast[lambda meta: (triton.cdiv(n, 4 * block),)](g, u, out, n)
    return out
