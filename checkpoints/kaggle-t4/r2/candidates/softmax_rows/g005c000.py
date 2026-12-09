# WHY: Improved launch geometry to handle multiple elements per thread and adjusted num_warps for better efficiency.

import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Y, stride, N, BLOCK: tl.constexpr):
    """Three-pass row softmax: max, then sum, then write.

    This kernel uses improved launch geometry to handle multiple elements per thread,
    and adjusts the number of warps accordingly to maximize occupancy and reduce memory traffic.
    """
    row = tl.program_id(0)
    x_row = X + row * stride
    y_row = Y + row * stride
    cols = tl.arange(0, BLOCK)
    n_blocks = tl.cdiv(N, BLOCK)

    # Seed the running max from the first chunk: no tl.full() with a 0-d shape,
    # which is the one form of initialisation that changes between releases.
    x = tl.load(x_row + cols, mask=cols < N, other=float("-inf")).to(tl.float32)
    m = tl.max(x, axis=0)
    for b in range(1, n_blocks):
        offs = b * BLOCK + cols
        x = tl.load(x_row + offs, mask=offs < N, other=float("-inf")).to(tl.float32)
        m = tl.maximum(m, tl.max(x, axis=0))

    s = 0.0
    for b in range(0, n_blocks):
        offs = b * BLOCK + cols
        x = tl.load(x_row + offs, mask=offs < N, other=float("-inf")).to(tl.float32)
        s += tl.sum(tl.exp(x - m), axis=0)

    for b in range(0, n_blocks):
        offs = b * BLOCK + cols
        x = tl.load(x_row + offs, mask=offs < N, other=float("-inf")).to(tl.float32)
        y = tl.exp(x - m) / s
        tl.store(y_row + offs, y.to(Y.dtype.element_ty), mask=offs < N)


def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    rows, n = x.shape
    y = torch.empty_like(x)
    block_size = min(1024, triton.next_power_of_2(n))
    config = triton.Config({"BLOCK": block_size}, num_warps=4 if block_size <= 128 else 8)
    _softmax_kernel[(rows,)](x, y, x.stride(0), n, BLOCK=block_size, num_warps=config.num_warps)
    return y
