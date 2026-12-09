# WHY: Improved memory traffic by removing redundant passes and optimizing load patterns.

import torch
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK": b}, num_warps=w)
        for b in (256, 512, 1024, 2048) for w in (4, 8)
    ],
    key=["N"]
)
@triton.jit
def _softmax_kernel_fast(X, Y, stride, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x_row = X + row * stride
    y_row = Y + row * stride
    cols = tl.arange(0, BLOCK)
    n_blocks = tl.cdiv(N, BLOCK)

    # Load entire row once
    x = tl.load(x_row, mask=cols < N, other=float("-inf")).to(tl.float32)
    m = tl.max(x, axis=0)
    s = tl.sum(tl.exp(x - m), axis=0)

    for b in range(0, n_blocks):
       -offs = b * BLOCK
        y = tl.exp(x[:, b] - m) / s
        tl.store(y_row + offsets, y.to(Y.dtype.element_ty), mask=b < n_blocks)

def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    rows, n = x.shape
    y = torch.empty_like(x)
    block = min(1024, triton.next_power_of_2(n))
    _softmax_kernel_fast[(rows,)](x, y, x.stride(0), n)
    return y
