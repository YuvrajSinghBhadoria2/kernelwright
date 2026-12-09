# WHY: Using autotune to find optimal BLOCK and num_warps for each shape.

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 128}, num_warps=8),
        triton.Config({"BLOCK": 256}, num_warps=8),
        triton.Config({"BLOCK": 512}, num_warps=8),
        triton.Config({"BLOCK": 1024}, num_warps=8),
    ],
    key=["N"],
)
@triton.jit
def _softmax_kernel(X, Y, stride, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x_row = X + row * stride
    y_row = Y + row * stride
    cols = tl.arange(0, BLOCK)
    n_blocks = tl.cdiv(N, BLOCK)

    # Initialize max value
    x = tl.load(x_row + cols, mask=cols < N, other=float("-inf")).to(tl.float32)
    m = tl.max(x, axis=0)

    # Compute exponentials and sum
    exp_sum = 0.0
    for b in range(0, n_blocks):
        offs = b * BLOCK + cols
        x = tl.load(x_row + offs, mask=offs < N, other=float("-inf")).to(tl.float32)
        exp_values = tl.exp(x - m)
        exp_sum += tl.sum(exp_values, axis=0)

    # Normalize
    for b in range(0, n_blocks):
        offs = b * BLOCK + cols
        x = tl.load(x_row + offs, mask=offs < N, other=float("-inf")).to(tl.float32)
        y = tl.exp(x - m) / exp_sum
        tl.store(y_row + offs, y.to(Y.dtype.element_ty), mask=offs < N)


def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    rows, n = x.shape
    y = torch.empty_like(x)
    block = min(1024, triton.next_power_of_2(n))
    _softmax_kernel[(rows,)](x, y, x.stride(0), n, BLOCK=block, num_warps=8)
    return y
