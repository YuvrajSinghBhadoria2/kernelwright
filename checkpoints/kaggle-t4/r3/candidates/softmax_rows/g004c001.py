import torch
import triton
import triton.language as tl


# WHY: Autotune the BLOCK parameter to find the best configuration for the T4 GPU.
@triton.autotune(
    configs=[
        triton.Config({"BLOCK": b}, num_warps=w)
        for b in (256, 512, 1024, 2048) 
        for w in (4, 8)
    ],
    key=["n"],
)
@triton.jit
def _softmax_kernel(X, Y, stride, N, BLOCK: tl.constexpr):
    """Three-pass row softmax: max, then sum, then write.

    The row is walked in BLOCK-sized chunks instead of loaded whole, because a
    32768-wide row of fp32 does not fit in the register file of an SM. This is
    the honest baseline: two extra global reads are exactly the cost a fused
    single-pass (online) softmax removes, which is the win a candidate has to
    earn.
    """
    row = tl.program_id(0)
    x_row = X + row * stride
    y_row = Y + row * stride
    cols = tl.arange(0, BLOCK)
    n_blocks = tl.cdiv(N, BLOCK)

    # Seed the running max from the first chunk: no tl.full() with a 0-d shape,
    # which is the one form of initialisation that changes between releases.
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
    # Adjusting grid shape based on number of rows
    if rows <= 40:
        grid_shape = (rows,)
    else:
        grid_shape = ((rows + 39) // 40, 40)
    
    # Launch kernel with autotuned parameters
    _softmax_kernel[grid_shape](x, y, x.stride(0), n)
    return y
