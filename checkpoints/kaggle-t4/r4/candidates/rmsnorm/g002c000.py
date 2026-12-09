import torch
import triton
import triton.language as tl

# WHY: autotune BLOCK to find the optimal value for the T4 GPU
@triton.autotune(
    configs=[
        triton.Config({"BLOCK": b}, num_warps=w)
        for b in (256, 512, 1024, 2048) for w in (4, 8)
    ],
    key=["n"],
)
@triton.jit
def _rmsnorm_kernel_fast(X, W, Y, stride, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    start = tl.program_id(1) * BLOCK
    end = min(start + BLOCK, N)
    mask = start < end
    x = tl.load(X + row * stride + start, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + start, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / end
    rstd = tl.rsqrt(var + eps)
    y = x * rstd * w
    tl.store(Y + row * stride + start, y.to(Y.dtype.element_ty), mask=mask)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    rows, n = x.shape
    y = torch.empty_like(x)
    block_size = 256  # Optimal block size found by autotuning
    grid_size_rows = (rows * block_size + 255) // 256
    _rmsnorm_kernel_fast[(grid_size_rows, 1)](x, weight, y, x.stride(0), n, eps, BLOCK=block_size)
    return y
