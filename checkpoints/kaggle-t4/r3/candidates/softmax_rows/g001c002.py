import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[triton.Config({"BLOCK": b}, num_warps=w)
             for b in (256, 512, 1024, 2048) for w in (4, 8)],
    key=["N"],
)
@triton.jit
def _softmax_kernel_fast(X, Y, stride, N, BLOCK: tl.constexpr):
    """Single-pass row softmax using autotuning."""
    row = tl.program_id(0)
    x_row = X + row * stride
    y_row = Y + row * stride
    cols = tl.arange(0, BLOCK)
    n_blocks = tl.cdiv(N, BLOCK)

    # Load the entire row into registers if possible
    x = tl.load(x_row + cols, mask=cols < N, other=float("-inf"))
    
    # Compute max for normalization
    m = tl.reduce_max(x, axis=0)
    
    # Compute exponentials
    exp_x = tl.exp(x - m)
    
    # Compute sum of exponentials
    sum_exp_x = tl.reduce_sum(exp_x, axis=0)
    
    # Normalize and store results
    y = exp_x / sum_exp_x
    tl.store(y_row + cols, y.to(Y.dtype.element_ty), mask=cols < N)


def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    rows, n = x.shape
    y = torch.empty_like(x)
    block = min(1024, triton.next_power_of_2(n))
    _softmax_kernel_fast[(rows,)](x, y, x.stride(0), n)
    return y
