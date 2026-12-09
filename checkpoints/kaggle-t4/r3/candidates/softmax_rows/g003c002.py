# WHY: Autotuning and launching geometry to handle varying row sizes efficiently

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": b, "NUM_WARPS": w}, num_warps=w)
        for b in (64, 128, 256, 512) for w in (1, 2, 4, 8)
    ],
    key=["N"]
)
@triton.jit
def _softmax_kernel_fast(X, Y, stride, N, BLOCK: tl.constexpr, NUM_WARPS: tl.constexpr):
    """Autotuned three-pass row softmax using efficient launch geometry."""
    row = tl.program_id(0)
    x_row = X + row * stride
    y_row = Y + row * stride
    cols = tl.arange(0, BLOCK)
    n_blocks = tl.cdiv(N, BLOCK)

    x = tl.load(x_row + cols, mask=cols < N, other=float("-inf"))
    m = tl.max(x, axis=0)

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
    _softmax_kernel_fast[(rows, 1)](x, y, x.stride(0), n, BLOCK=block, NUM_WARPS=8)
    return y
