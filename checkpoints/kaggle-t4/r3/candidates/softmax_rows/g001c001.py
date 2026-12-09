import torch
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK": b}, num_warps=w)
        for b in (256, 512, 1024, 2048) 
        for w in (4, 8)
    ],
    key=["rows", "N"]
)
@triton.jit
def _softmax_kernel_fast(X, Y, stride, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x_row = X + row * stride
    y_row = Y + row * stride
    cols = tl.arange(0, BLOCK)
    n_blocks = tl.cdiv(N, BLOCK)

    # Seed the running max from the first chunk
    x = tl.load(x_row + cols, mask=cols < N, other=float("-inf"))
    m = tl.max(x, axis=0)
    
    # Calculate exponentials
    exp_xm = tl.exp(x - m)
    
    # Compute sums
    s = 0.0
    for b in range(n_blocks):
        s += tl.sum(exp_xm[b*BLOCK:(b+1)*BLOCK], axis=0)
    
    # Normalize
    y = exp_xm / s
    
    # Store results
    tl.store(y_row + cols, y.to(Y.dtype.element_ty), mask=cols < N)

def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    rows, n = x.shape
    y = torch.empty_like(x)
    _softmax_kernel_fast[(rows,)](x, y, x.stride(0), n)
    return y
