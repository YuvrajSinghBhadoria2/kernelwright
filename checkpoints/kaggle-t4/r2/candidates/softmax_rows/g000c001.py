# WHY: Using vectorization to load more elements per thread and setting the grid shape to be 1D over the entire tensor.

import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Y, stride, N, BLOCK: tl.constexpr):
    """Four-pass row softmax using vectorization: max, sum, exp, and write.

    Vectorize the loads to maximize coalescing and reduce global memory accesses.
    The grid shape is adjusted to use 40 SMs more efficiently.
    """
    row = tl.program_id(0)
    col_base = tl.program_id(1) * 4
    x_row = X + row * stride
    y_row = Y + row * stride
    cols = tl.arange(col_base, col_base + 4)
    n_blocks = tl.cdiv(N, BLOCK)
    vec_size = 4

    # Seed the running max from the first chunk: no tl.full() with a 0-d shape,
    # which is the one form of initialisation that changes between releases.
    x = tl.load(x_row + cols * vec_size, mask=cols * vec_size < N, other=float("-inf")).to(tl.float32)
    m = tl.max(x, axis=0)
    for b in range(1, n_blocks):
        offs = b * BLOCK + cols * vec_size
        x = tl.load(x_row + offs, mask=offs < N, other=float("-inf")).to(tl.float32)
        m = tl.maximum(m, tl.max(x, axis=0))

    s = 0.0
    for b in range(0, n_blocks):
        offs = b * BLOCK + cols * vec_size
        x = tl.load(x_row + offs, mask=offs < N, other=float("-inf")).to(tl.float32)
        s += tl.sum(tl.exp(x - m), axis=0)

    for b in range(0, n_blocks):
        offs = b * BLOCK + cols * vec_size
        x = tl.load(x_row + offs, mask=offs < N, other=float("-inf")).to(tl.float32)
        y = tl.exp(x - m) / s
        tl.store(y_row + offs, y.to(Y.dtype.element_ty), mask=offs < N)


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 128}, num_warps=4),
        triton.Config({"BLOCK": 256}, num_warps=4),
    ],
    key=["N"]
)
def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    rows, n = x.shape
    y = torch.empty_like(x)
    block = min(1024, triton.next_power_of_2(n))
    grid = ((rows,), (tl.next_pow_of_two(n // 4),))
    _softmax_kernel[grid](x, y, x.stride(0), n, BLOCK=block, num_warps=4)
    return y
