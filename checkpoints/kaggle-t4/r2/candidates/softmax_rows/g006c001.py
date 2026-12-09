# WHY: autotune for different block sizes and warp counts to find the optimal configuration

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 128, "NUM_WARPS": 4}, num_warps=4),
        triton.Config({"BLOCK": 256, "NUM_WARPS": 4}, num_warps=4),
        triton.Config({"BLOCK": 512, "NUM_WARPS": 4}, num_warps=4),
        triton.Config({"BLOCK": 128, "NUM_WARPS": 8}, num_warps=8),
        triton.Config({"BLOCK": 256, "NUM_WARPS": 8}, num_warps=8),
        triton.Config({"BLOCK": 512, "NUM_WARPS": 8}, num_warps=8),
    ],
    key=["N"],
)
@triton.jit
def _softmax_kernel(X, Y, stride, N, BLOCK: tl.constexpr, NUM_WARPS: tl.constexpr):
    row = tl.program_id(0)
    x_row = X + row * stride
    y_row = Y + row * stride
    cols = tl.arange(0, BLOCK)
    n_blocks = tl.cdiv(N, BLOCK)

    x_max = float("-inf")
    for b in range(n_blocks):
        offs = b * BLOCK + cols
        x = tl.load(x_row + offs, mask=offs < N, other=float("-inf"))
        x_max = tl.maximum(x_max, tl.max(x, axis=0))

    exp_sum = 0.0
    for b in range(n_blocks):
        offs = b * BLOCK + cols
        x = tl.load(x_row + offs, mask=offs < N, other=float("-inf"))
        exp_x = tl.exp(x - x_max)
        exp_sum += tl.sum(exp_x, axis=0)

    exp_inv_sum = 1.0 / exp_sum
    for b in range(n_blocks):
        offs = b * BLOCK + cols
        x = tl.load(x_row + offs, mask=offs < N, other=float("-inf"))
        exp_x = tl.exp(x - x_max)
        y = exp_x * exp_inv_sum
        tl.store(y_row + offs, y.to(Y.dtype.element_ty), mask=offs < N)


def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    rows, n = x.shape
    y = torch.empty_like(x)
    block = min(512, triton.next_power_of_2(n))  # Adjust the maximum block size if needed
    _softmax_kernel[(rows,)](x, y, x.stride(0), n, BLOCK=block, num_warps=4)
    return y
