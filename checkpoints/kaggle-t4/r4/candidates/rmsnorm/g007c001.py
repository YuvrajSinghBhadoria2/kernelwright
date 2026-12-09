import torch
import triton
import triton.language as tl


# WHY: Autotune the kernel for different block sizes and number of warps.
@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 256, "NUM_WARPS": 4}),
        triton.Config({"BLOCK": 512, "NUM_WARPS": 4}),
        triton.Config({"BLOCK": 1024, "NUM_WARPS": 4}),
        triton.Config({"BLOCK": 2048, "NUM_WARPS": 4})
    ],
    key=["N"]
)
@triton.jit
def _rmsnorm_autotuned_kernel(X, W, Y, stride, N, eps, BLOCK: tl.constexpr, NUM_WARPS: tl.constexpr):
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
    block_size = triton.next_power_of_2(n)
    _rmsnorm_autotuned_kernel[
        lambda meta: (
            triton.cdiv(rows, block_size),
            triton.cdiv(n, block_size)
        )
    ](x, weight, y, x.stride(0), n, eps, BLOCK=block_size, NUM_WARPS=4)
    return y
