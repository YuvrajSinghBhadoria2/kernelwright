# WHY: Autotuning to find optimal BLOCK size and number of warps

import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 256, "NUM_WARPS": 4}),
        triton.Config({"BLOCK": 256, "NUM_WARPS": 8}),
        triton.Config({"BLOCK": 512, "NUM_WARPS": 4}),
        triton.Config({"BLOCK": 512, "NUM_WARPS": 8}),
        triton.Config({"BLOCK": 1024, "NUM_WARPS": 4}),
        triton.Config({"BLOCK": 1024, "NUM_WARPS": 8}),
        triton.Config({"BLOCK": 2048, "NUM_WARPS": 4}),
        triton.Config({"BLOCK": 2048, "NUM_WARPS": 8}),
    ],
    key=["N"],
)
@triton.jit
def _rmsnorm_kernel(X, W, Y, stride, N, eps, BLOCK: tl.constexpr, NUM_WARPS: tl.constexpr):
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
    block = triton.next_power_of_2(n)
    _rmsnorm_kernel[(rows,)](x, weight, y, x.stride(0), n, eps, BLOCK=block, num_warps=8)
    return y
