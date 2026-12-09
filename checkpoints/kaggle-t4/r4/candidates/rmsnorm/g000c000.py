# WHY: Using autotuning to find optimal launch parameters for different row sizes.

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": b}, num_warps=w) for b in (256, 512, 1024, 2048) for w in (4, 8)
    ],
    key=["rows", "N"],
)
@triton.jit
def _rmsnorm_autotuned_kernel(X, W, Y, stride, N, eps, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    start_col = tl.program_id(1) * BLOCK
    end_col = start_col + BLOCK
    mask = end_col < N
    x = tl.load(X + row * stride + start_col, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + start_col, mask=mask, other=0.0).to(tl.float32)
    var = tl.sum(x * x, axis=0) / N
    rstd = tl.rsqrt(var + eps)
    y = x * rstd * w
    tl.store(Y + row * stride + start_col, y.to(Y.dtype.element_ty), mask=mask)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    rows, n = x.shape
    y = torch.empty_like(x)
    block = triton.next_power_of_2(n)
    _rmsnorm_autotuned_kernel[
        lambda meta: (
            triton.cdiv(rows, meta["BLOCK"]),
            triton.cdiv(n, meta["BLOCK"]),
        )
    ](x, weight, y, x.stride(0), n, eps, BLOCK=block)
    return y
