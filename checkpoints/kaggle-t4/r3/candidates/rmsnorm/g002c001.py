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
def _rmsnorm_kernel_fast(X, W, Y, stride, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    start_col = tl.program_id(1) * BLOCK
    end_col = min(start_col + BLOCK, N)
    
    # Load the partial block and zero out remaining columns
    x_block = tl.zeros([BLOCK], dt=tl.float32)
    w_block = tl.zeros([BLOCK], dt=tl.float32)
    x = tl.load(X + row * stride + start_col, mask=end_col > start_col, other=0.0)
    w = tl.load(W + start_col, mask=end_col > start_col, other=0.0)
    x_block[start_col:end_col] = x
    w_block[start_col:end_col] = w
    
    # Compute variance
    var = tl.sum(x_block * x_block, axis=0) / N
    
    # Compute reciprocal square root
    rstd = tl.rsqrt(var + eps)
    
    # Scale and store result
    y_block = x_block * rstd[:, None] * w_block[:, None]
    tl.store(Y + row * stride + start_col, y_block[:end_col - start_col].to(Y.dtype.element_ty), mask=end_col > start_col)

def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    rows, n = x.shape
    y = torch.empty_like(x)
    block = triton.next_power_of_2(n)
    grid_x = (rows,)
    grid_y = ((n + block - 1) // block,)
    _rmsnorm_kernel_fast[(grid_x, grid_y)](x, weight, y, x.stride(0), n, eps)
    return y
