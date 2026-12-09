# WHY: Memory traffic optimization by dropping redundant passes and using fused operations

import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Y, stride, N, BLOCK: tl.constexpr):
    """Two-pass row softmax: max, then fused exp-sum and write.

    Fuses the exponentiation and summation into a single pass to reduce memory
    traffic. This should significantly improve performance while staying within
    the memory budget constraints.
    """
    row = tl.program_id(0)
    x_row = X + row * stride
    y_row = Y + row * stride
    cols = tl.arange(0, BLOCK)
    n_blocks = tl.cdiv(N, BLOCK)

    # Seed the running max from the first chunk: no tl.full() with a 0-d shape,
    # which is the one form of initialization that changes between releases.
    x = tl.load(x_row + cols, mask=cols < N, other=float("-inf")).to(tl.float32)
    m = tl.max(x, axis=0)
    for b in range(1, n_blocks):
        offs = b * BLOCK + cols
        x = tl.load(x_row + offs, mask=offs < N, other=float("-inf")).to(tl.float32)
        m = tl.maximum(m, tl.max(x, axis=0))

    s_and_y = tl.zeros((N,), dtype=tl.float32)
    for b in range(0, n_blocks):
        offs = b * BLOCK + cols
        x = tl.load(x_row + offs, mask=offs < N, other=float("-inf")).to(tl.float32)
        e_x = tl.exp(x - m)
        s_and_y[offs] = tl.sum(e_x, axis=0)
        tl.store(y_row + offs, e_x / s_and_y[offs], mask=offs < N)

    tl.sync_mem()
    s = tl.reduce_overload(s_and_y, op=tl.math.add, dtype=tl.float32)
    s_and_y /= s
    tl.store(y_row + cols, s_and_y[offs], mask=offs < N)


def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    rows, n = x.shape
    y = torch.empty_like(x)
    block = min(1024, triton.next_power_of_2(n))
    _softmax_kernel[(rows,)](x, y, x.stride(0), n, BLOCK=block, num_warps=8)
    return y
