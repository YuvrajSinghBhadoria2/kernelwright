# WHY: Autotuning to find optimal BLOCK size and using a flat 1D grid to maximize parallelism

import torch
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK": b}, num_warps=4) for b in (256, 512, 1024, 2048)
    ],
    key=["N"],
)
@triton.jit
def _rmsnorm_kernel(X, W, Y, stride, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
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
    # Using a flat 1D grid to maximize parallelism
    grid = (tl.cdiv(rows * n, 256), 1)  # Assuming 256 is the largest BLOCK we will use
    _rmsnorm_kernel[(grid,)](x, weight, y, x.stride(0), n, eps)
    return y
