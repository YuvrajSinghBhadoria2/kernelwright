# WHY: Autotuning the kernel to find the best configuration for different block sizes and warp numbers
import torch
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK": b}, num_warps=w)
        for b in (256, 512, 1024, 2048) 
        for w in (4, 8)
    ],
    key=["N"]
)
@triton.jit
def _softmax_kernel_autotune(X, Y, stride, N, BLOCK: tl.constexpr):
    """Autotuned three-pass row softmax using the maximum effective memory bandwidth."""
    
    row = tl.program_id(0)
    x_row = X + row * stride
    y_row = Y + row * stride
    
    cols = tl.arange(0, BLOCK)
    n_blocks = tl.cdiv(N, BLOCK)
    
    # Initialize max values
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
        tl.store(y_row + offs, y, mask=offs < N)

def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    rows, N = x.shape
    y = torch.empty_like(x)
    _softmax_kernel_autotune[(rows,)](x, y, x.stride(0), N, num_warps=8)
    return y
