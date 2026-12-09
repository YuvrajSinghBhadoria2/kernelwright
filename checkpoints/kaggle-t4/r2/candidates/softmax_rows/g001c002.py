# WHY: Autotuning to find the best BLOCK and num_warp configuration

import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Y, stride, N, BLOCK: tl.constexpr):
    """Autotuned three-pass row softmax"""
    row = tl.program_id(0)
    x_row = X + row * stride
    y_row = Y + row * stride
    cols = tl.arange(0, BLOCK)
    n_blocks = tl.cdiv(N, BLOCK)

    # Seed the running max from the first chunk
    x = tl.load(x_row + cols, mask=cols < N, other=float("-inf")).to(tl.float32)
    m = tl.max(x, axis=0)

    # Second pass to calculate sum exponentials
    s = 0.0
    for b in range(0, n_blocks):
        offs = b * BLOCK + cols
        x = tl.load(x_row + offs, mask=offs < N, other=float("-inf")).to(tl.float32)
        s += tl.sum(tl.exp(x - m), axis=0)

    # Third pass to compute the final result
    for b in range(0, n_blocks):
        offs = b * BLOCK + cols
        x = tl.load(x_row + offs, mask=offs < N, other=float("-inf")).to(tl.float32)
        y = tl.exp(x - m) / s
        tl.store(y_row + offs, y.to(Y.dtype.element_ty), mask=offs < N)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 256, "num_warps": 4}, num_warps=4),
        triton.Config({"BLOCK": 512, "num_warps": 4}, num_warps=4),
        triton.Config({"BLOCK": 1024, "num_warps": 4}, num_warps=4),
        triton.Config({"BLOCK": 256, "num_warps": 8}, num_warps=8),
        triton.Config({"BLOCK": 512, "num_warps": 8}, num_warps=8),
        triton.Config({"BLOCK": 1024, "num_warps": 8}, num_warps=8),
    ],
    key=["N"],
)
def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    rows, n = x.shape
    y = torch.empty_like(x)
    _softmax_kernel[(rows,)](x, y, x.stride(0), n, BLOCK=tl.BLOCK, num_warps=tl.num_warps)
    return y
