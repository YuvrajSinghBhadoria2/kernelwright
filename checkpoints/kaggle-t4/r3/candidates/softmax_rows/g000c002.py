import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": b}, num_warps=w)
        for b in (256, 512, 1024, 2048)
        for w in (4, 8)
    ],
    key=["N"],
)
@triton.jit
def _softmax_kernel(X, Y, stride, N, BLOCK: tl.constexpr):
    """Autotuned three-pass row softmax."""
    row = tl.program_id(0)
    x_row = X + row * stride
    y_row = Y + row * stride
    cols = tl.arange(0, BLOCK)
    n_blocks = tl.cdiv(N, BLOCK)

    # Seed the running max from the first chunk.
    x = tl.load(x_row + cols, mask=cols < N, other=float("-inf")).to(tl.float32)
    m = tl.max(x, axis=0)

    # Calculate exponential of x-m and sum across blocks.
    exp_x_m = tl.exp(x - m)
    s = tl.zeros([1], dtype=tl.float32)
    for b in range(n_blocks):
        off = b * BLOCK + cols
        s += tl.sum(exp_x_m[off], axis=0)

    # Normalize and store the result.
    inv_s = 1 / s
    for b in range(n_blocks):
        off = b * BLOCK + cols
        y = exp_x_m[off] * inv_s
        tl.store(y_row + off, y.to(Y.dtype.element_ty), mask=off < N)


def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    rows, n = x.shape
    y = torch.empty_like(x)
    block = min(1024, triton.next_power_of_2(n))
    grid = (triton.cdiv(rows, block), 1)
    _softmax_kernel[grid](x, y, x.stride(0), n, BLOCK=block)
    return y
