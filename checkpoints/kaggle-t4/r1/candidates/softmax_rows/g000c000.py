import torch
import triton
import triton.language as tl


@triton.jit
def _softmax_kernel(X, Y, stride, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x_row = X + row * stride
    y_row = Y + row * stride
    cols = tl.arange(0, BLOCK)
    n_blocks = tl.cdiv(N, BLOCK)

    # Seed the running max from the first chunk
    x = tl.load(x_row + cols, mask=cols < N, other=float("-inf"))
    m = tl.max(x, axis=0)

    # Compute exp(x - m) and accumulate the sum
    s = tl.zeros([1], dt=tl.float32)
    for b in range(n_blocks):
        offs = b * BLOCK + cols
        x = tl.load(x_row + offs, mask=offs < N, other=float("-inf"))
        e_x = tl.exp(x - m)
        s += tl.sum(e_x, axis=0)

    # Normalize and store the result
    for b in range(n_blocks):
        offs = b * BLOCK + cols
        x = tl.load(x_row + offs, mask=offs < N, other=float("-inf"))
        y = e_x / s
        tl.store(y_row + offs, y.to(Y.dtype.element_ty), mask=offs < N)


def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    rows, n = x.shape
    y = torch.empty_like(x)
    block = min(1024, triton.next_power_of_2(n))
    _softmax_kernel[(rows,)](x, y, x.stride(0), n, BLOCK=block, num_warps=8)
    return y
