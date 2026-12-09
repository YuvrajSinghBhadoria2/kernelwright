import torch
import triton
import triton.language as tl

# WHY: Autotune to find optimal BLOCK size for performance

@triton.autotune(
    configs=[triton.Config({"BLOCK": b}, num_warps=w)
             for b in (256, 512, 1024, 2048) for w in (4, 8)],
    key=["rows", "N"],
)
@triton.jit
def _softmax_kernel_fast(X, Y, stride, N, rows, BLOCK: tl.constexpr):
    """Autotuned three-pass row softmax: max, then sum, then write."""
    row = tl.program_id(0)
    x_row = X + row * stride
    y_row = Y + row * stride
    cols = tl.arange(0, BLOCK)
    n_blocks = tl.cdiv(N, BLOCK)

    # Initialize max value
    max_val = float("-inf")
    for b in range(n_blocks):
        offs = b * BLOCK + cols
        x = tl.load(x_row + offs, mask=offs < N, other=float("-inf"))
        max_val = tl.maximum(max_val, tl.max(x, axis=0))

    # Compute exponentials and sum
    exp_sum = 0.0
    for b in range(n_blocks):
        offs = b * BLOCK + cols
        x = tl.load(x_row + offs, mask=offs < N, other=float("-inf"))
        exp_vals = tl.exp(x - max_val)
        exp_sum += tl.sum(exp_vals, axis=0)

    # Normalize and store results
    for b in range(n_blocks):
        offs = b * BLOCK + cols
        x = tl.load(x_row + offs, mask=offs < N, other=float("-inf"))
        exp_vals = tl.exp(x - max_val) / exp_sum
        tl.store(y_row + offs, exp_vals.to(Y.dtype.element_ty), mask=offs < N)


def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    rows, n = x.shape
    y = torch.empty_like(x)
    _softmax_kernel_fast[(rows,)](x, y, x.stride(0), n, rows, BLOCK=None, num_warps=None)
    return y
