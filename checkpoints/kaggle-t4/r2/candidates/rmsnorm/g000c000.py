# WHY: Using vectorized load and store operations to improve memory bandwidth utilization.

import torch
import triton
import triton.language as tl


@triton.jit
def _rmsnorm_kernel(X, W, Y, stride, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    col_start = tl.program_id(1) * 4
    cols = tl.arange(col_start, min(col_start + 4, N))
    mask = cols < N
    x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(var + eps)
    y = x * rstd * w
    tl.store(Y + row * stride + cols, y.to(Y.dtype.element_ty), mask=mask)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    rows, n = x.shape
    y = torch.empty_like(x)
    grid = (rows, triton.cdiv(n, 4))
    _rmsnorm_kernel[grid](x, weight, y, x.stride(0), n, eps, BLOCK=32, num_warps=4)
    return y
