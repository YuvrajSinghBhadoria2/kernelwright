import torch
import triton
import triton.language as tl

# WHY: Autotuning the kernel size for optimal performance

@triton.autotune(
    configs=[triton.Config({"BLOCK": b}, num_warps=w)
             for b in (256, 512, 1024, 2048) for w in (4, 8)],
    key=["N"],
)
@triton.jit
def _rmsnorm_autotuned_kernel(X, W, Y, stride, N, eps, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row_offset = pid // (BLOCK // 32)
    col_offset = pid % (BLOCK // 32) * 32
    
    row = row_offset * (BLOCK // 32)
    cols = tl.arange(col_offset, min(N, col_offset + 32))
    
    mask = cols < N
    x = tl.load(X + row * stride + cols, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + cols, mask=mask, other=0.0).to(tl.float32)
    
    var = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(var + eps)
    y = x * rstd * w
    
    tl.store(Y + row * stride + cols, y.to(Y.dtype.element_ty), mask=mask)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    rows, n = x.shape
    y = torch.empty_like(x)
    block = triton.next_power_of_2(n)
    _rmsnorm_autotuned_kernel[(rows,)](x, weight, y, x.stride(0), n, eps, BLOCK=block, num_warps=8)
    return y
