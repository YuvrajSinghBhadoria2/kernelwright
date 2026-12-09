import torch
import triton
import triton.language as tl

# WHY: Using autotuning to find the best configuration for the given shapes.
@triton.autotune(
    configs=[triton.Config({"BLOCK": b}, num_warps=w)
             for b in [512] for w in [4]],  # Autotune for BLOCK=512 with num_warps=4
    key=["N"],
)
@triton.jit
def _rmsnorm_autotuned_kernel(X, W, Y, stride, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK)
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
    _rmsnorm_autotuned_kernel[lambda meta: (triton.cdiv(rows, meta["BLOCK"]),)](x, weight, y, x.stride(0), n, eps)
    return y
