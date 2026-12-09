# WHY: autotune to find optimal configuration for different input sizes

import torch
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK": b}, num_warps=w)
        for b in (256, 512, 1024, 2048) for w in (4, 8)
    ],
    key=["N"],
)
@triton.jit
def _rmsnorm_kernel(X, W, Y, stride, N, eps, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row_start = pid * BLOCK
    row_end = min(row_start + BLOCK, N)
    col_range = tl.arange(row_start, row_end)
    
    # Load the entire block of columns
    x = tl.load(X + row_start * stride + col_range, mask=col_range < N, other=0.0).to(tl.float32)
    w = tl.load(W + col_range, mask=col_range < N, other=0.0).to(tl.float32)
    
    # Compute variance
    var = tl.sum(x * x, axis=0) / row_end
    rstd = tl.rsqrt(var + eps)
    
    # Broadcast rstd and w across the batch dimension
    rstd_expanded = tl.broadcast(rstd, (row_end,))
    w_expanded = tl.broadcast(w, (row_end,))
    
    # Store the result back to Y
    y = x * rstd_expanded * w_expanded
    tl.store(Y + row_start * stride + col_range, y.to(Y.dtype.element_ty), mask=col_range < N)

def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    rows, n = x.shape
    y = torch.empty_like(x)
    _rmsnorm_kernel[(triton.cdiv(rows, BLOCK),)](x, weight, y, x.stride(0), n, eps)
    return y
