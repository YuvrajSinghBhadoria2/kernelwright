# WHY: Launch geometry optimization to handle rows more efficiently

import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Y, stride, N, BLOCK: tl.constexpr):
    """Optimized three-pass row softmax using efficient launch geometry."""
    row = tl.program_id(0)
    x_row = X + row * stride
    y_row = Y + row * stride
    cols = tl.arange(0, BLOCK)
    n_blocks = tl.cdiv(N, BLOCK)

    # Load the first block separately to initialize the maximum value
    x_first_block = tl.load(x_row + cols, mask=cols < N, other=float("-inf"))
    m = tl.max(x_first_block, axis=0)

    # Update the maximum value for subsequent blocks
    for b in range(1, n_blocks):
        x_next_block = tl.load(x_row + b * BLOCK + cols, mask=cols < N, other=float("-inf"))
        m = tl.maximum(m, tl.max(x_next_block, axis=0))

    # Compute the sum of exponentials
    s = 0.0
    for b in range(0, n_blocks):
        x = tl.load(x_row + b * BLOCK + cols, mask=cols < N, other=float("-inf")).to(tl.float32)
        exp_x = tl.exp(x - m)
        s += tl.sum(exp_x, axis=0)

    # Store the result
    for b in range(0, n_blocks):
        x = tl.load(x_row + b * BLOCK + cols, mask=cols < N, other=float("-inf")).to(tl.float32)
        exp_x = tl.exp(x - m)
        y = exp_x / s
        tl.store(y_row + b * BLOCK + cols, y.to(Y.dtype.element_ty), mask=cols < N)


def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    rows, n = x.shape
    y = torch.empty_like(x)
    block_size = min(1024, triton.next_power_of_2(n)) // 4  # Adjust BLOCK to handle 4-16 elements per thread
    num_warps = 8
    _softmax_kernel[(rows,)](x, y, x.stride(0), n, BLOCK=block_size, num_warps=num_warps)
    return y
