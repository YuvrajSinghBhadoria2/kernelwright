import torch
import triton
import triton.language as tl

# WHY: autotune for optimal performance across different input sizes
@triton.autotune(
    configs=[
        triton.Config({"BLOCK": b}, num_warps=w) for b in (256, 512, 1024, 2048) for w in (4, 8)
    ],
    key=["N"],
)
@triton.jit
def _rmsnorm_kernel_fast(X, W, Y, stride, N, eps, BLOCK: tl.constexpr):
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
    # Dynamic config based on input size
    block_size = 256 if n <= 2048 else 512 if n <= 4096 else 1024 if n <= 8192 else 2048
    _rmsnorm_kernel_fast[(rows,)][None](x, weight, y, x.stride(0), n, eps, BLOCK=block_size)
    return y
