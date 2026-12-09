import torch
import triton
import triton.language as tl

# WHY: Changed the launch geometry to handle 16 elements per thread, setting num_warps to 4. This helps fill the warp better and reduces divergence.

@triton.jit
def _softmax_kernel_fast(X, Y, stride, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x_row = X + row * stride
    y_row = Y + row * stride
    cols = tl.arange(0, BLOCK)
    n_blocks = tl.cdiv(N, BLOCK)

    # Seed the running max from the first chunk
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
    block_size = min(16, triton.next_power_of_2(n))  # Handle up to 16 elements per thread
    num_warps = 4  # Set number of warps to 4
    grid_size = (rows,)  # Use 1D grid over the whole tensor
    _softmax_kernel_fast[grid_size](x, y, x.stride(0), n, BLOCK=block_size, num_warps=num_warps)
    return y
