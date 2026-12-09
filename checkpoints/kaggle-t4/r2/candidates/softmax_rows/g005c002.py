# WHY: Autotune the kernel to find the best BLOCK size and num_warps for performance.

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 256, "num_warps": 4}, num_stages=2),
        triton.Config({"BLOCK": 512, "num_warps": 4}, num_stages=2),
        triton.Config({"BLOCK": 1024, "num_warps": 4}, num_stages=2),
        triton.Config({"BLOCK": 256, "num_warps": 8}, num_stages=2),
        triton.Config({"BLOCK": 512, "num_warps": 8}, num_stages=2),
        triton.Config({"BLOCK": 1024, "num_warps": 8}, num_stages=2),
    ],
    key=["N"],
)
@triton.jit
def _softmax_kernel(X, Y, stride, N, BLOCK: tl.constexpr, num_warps: tl.constexpr):
    row = tl.program_id(0)
    x_row = X + row * stride
    y_row = Y + row * stride
    cols = tl.arange(0, BLOCK)
    n_blocks = tl.cdiv(N, BLOCK)

    # Seed the running max from the first chunk: no tl.full() with a 0-d shape,
    # which is the one form of initialisation that changes between releases.
    x = tl.load(x_row + cols, mask=cols < N, other=float("-inf"))
    m = tl.max(x, axis=0)
    for b in range(1, n_blocks):
        offs = b * BLOCK + cols
        x = tl.load(x_row + offs, mask=offs < N, other=float("-inf"))
        m = tl.maximum(m, tl.max(x, axis=0))

    s = 0.0
    for b in range(0, n_blocks):
        offs = b * BLOCK + cols
        x = tl.load(x_row + offs, mask=offs < N, other=float("-inf"))
        s += tl.sum(tl.exp(x - m), axis=0)

    for b in range(0, n_blocks):
        offs = b * BLOCK + cols
        x = tl.load(x_row + offs, mask=offs < N, other=float("-inf"))
        y = tl.exp(x - m) / s
        tl.store(y_row + offs, y.to(Y.dtype.element_ty), mask=offs < N)


def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    rows, n = x.shape
    y = torch.empty_like(x)
    block = min(1024, triton.next_power_of_2(n))
    _softmax_kernel[(rows,)](x, y, x.stride(0), n, BLOCK=block, num_warps=8)
    return y
