import torch
import triton
import triton.language as tl

@triton.jit
def _rmsnorm_kernel(X, W, Y, stride, N, eps, BLOCK: tl.constexpr):
    i = tl.program_id(0)
    cols = tl.arange(i * BLOCK, min(i * BLOCK + BLOCK, N))
    mask = cols < N
    x = tl.load(X + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(var + eps)
    y = x * rstd * w
    tl.store(Y + cols, y.to(Y.dtype.element_ty), mask=mask)

def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    rows, n = x.shape
    y = torch.empty_like(x)
    block = 256
    grid = (n + block - 1) // block
    _rmsnorm_kernel[(grid,), (block,)](x, weight, y, x.stride(0), n, eps, BLOCK=block, num_warps=8)
    return y
