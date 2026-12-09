# WHY: Autotune configuration to optimize for different row sizes

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 256}, num_warps=4),
        triton.Config({"BLOCK": 512}, num_warps=8),
        triton.Config({"BLOCK": 1024}, num_warps=4),
    ],
    key=["N"],
)
@triton.jit
def _softmax_kernel_autotune(X, Y, stride, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x_row = X + row * stride
    y_row = Y + row * stride
    cols = tl.arange(0, BLOCK)
    n_blocks = tl.cdiv(N, BLOCK)

    # Load first block and find initial max
    x = tl.load(x_row + cols, mask=cols < N, other=float("-inf"))
    m = tl.max(x, axis=0)

    # Update max across blocks
    for b in range(1, n_blocks):
        offs = b * BLOCK + cols
        x_next = tl.load(x_row + offs, mask=offs < N, other=float("-inf"))
        m = tl.maximum(m, tl.max(x_next, axis=0))

    # Compute exponentials and sum
    exp_diff = tl.exp(x - m)
    s = tl.zeros([1], dtype=tl.float32)
    for b in range(0, n_blocks):
        exp_diff_b = exp_diff[b * BLOCK:(b + 1) * BLOCK]
        s += tl.sum(exp_diff_b, axis=0)

    # Normalize
    for b in range(0, n_blocks):
        exp_diff_b = exp_diff[b * BLOCK:(b + 1) * BLOCK]
        norm = exp_diff_b / s
        tl.store(y_row + b * BLOCK, norm, mask=b * BLOCK < N)


def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    rows, n = x.shape
    y = torch.empty_like(x)
    _softmax_kernel_autotune[(rows,)](x, y, x.stride(0), n, BLOCK=256 if n <= 256 else 512 if n <= 512 else 1024, num_warps=4 if n <= 256 else 8 if n <= 512 else 4)
    return y
