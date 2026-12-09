import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[triton.Config({"BLOCK": b}, num_warps=w)
             for b in (256, 512, 1024, 2048) for w in (4, 8)],
    key=["N"],
)
@triton.jit
def _rmsnorm_kernel_fast(X, W, Y, stride, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
    mask = cols < N
    x = tl.load(X + row * stride + cols, mask=mask, other=0.0)
    w = tl.load(W + cols, mask=mask, other=0.0)
    sum_x_squared = tl.sum(x * x, axis=0)
    variance = sum_x_squared / N
    rstd = tl.rsqrt(variance + eps)
    y = x * rstd * w
    tl.store(Y + row * stride + cols, y, mask=mask)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    rows, n = x.shape
    y = torch.empty_like(x)
    # Adjust the launch parameters based on the number of rows
    grid_size = max(1, (rows + 63) // 64)
    _rmsnorm_kernel_fast[(grid_size,), (BLOCK,) if isinstance(BLOCK, int) else tuple(BLOCK)](x, weight, y, x.stride(0), n, eps)
    return y
