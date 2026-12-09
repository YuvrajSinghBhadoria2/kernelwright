import torch
import triton
import triton.language as tl

# WHY: Autotuning to find the best BLOCK size for performance.
@triton.autotune(
    configs=[triton.Config({"BLOCK": b}, num_warps=w)
             for b in (256, 512, 1024, 2048) for w in (4, 8)],
    key=["N"],
)
@triton.jit
def _rmsnorm_kernel(X, W, Y, stride, N, eps, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    offset = pid * BLOCK
    cols = tl.arange(offset, min(offset + BLOCK, N))
    col_mask = cols < N
    
    # Load input and weights
    x = tl.load(X + stride * tl.program_id(0) + cols, mask=col_mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=col_mask, other=0.0).to(tl.float32)
    
    # Compute variance
    var = tl.sum(x * x, axis=0) / N
    
    # Compute reciprocal square root
    rstd = tl.rsqrt(var + eps)
    
    # Normalize and scale
    y = x * rstd * w
    
    # Store result
    tl.store(Y + stride * tl.program_id(0) + cols, y.to(Y.dtype.element_ty), mask=col_mask)

def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    rows, n = x.shape
    y = torch.empty_like(x)
    _rmsnorm_kernel[(triton.cdiv(n, BLOCK),)](x, weight, y, x.stride(0), n, eps)
    return y
