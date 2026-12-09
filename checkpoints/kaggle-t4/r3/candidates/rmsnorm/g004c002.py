import torch
import triton
import triton.language as tl


@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 256, "N_ROW": 1, "N_ELEMS": 4}, num_warps=4),
        triton.Config({"BLOCK": 256, "N_ROW": 2, "N_ELEMS": 2}, num_warps=4),
        triton.Config({"BLOCK": 256, "N_ROW": 4, "N_ELEMS": 1}, num_warps=4),
        triton.Config({"BLOCK": 512, "N_ROW": 1, "N_ELEMS": 2}, num_warps=4),
        triton.Config({"BLOCK": 512, "N_ROW": 2, "N_ELEMS": 1}, num_warps=4),
        triton.Config({"BLOCK": 1024, "N_ROW": 1, "N_ELEMS": 1}, num_warps=4),
    ],
    key=["rows", "N"],
)
@triton.jit
def _rmsnorm_kernel_autotuned(X, W, Y, stride, N, eps, N_ROW, N_ELEMS, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    cols = tl.arange(0, BLOCK) * N_ELEMS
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
    # WHY: Autotuning to optimize for different block sizes and row counts
    _rmsnorm_kernel_autotuned[
        lambda meta: (
            triton.cdiv(rows, meta["N_ROW"]),
            triton.cdiv(n, meta["BLOCK"] // meta["N_ELEMS"]),
        ),
    ](x, weight, y, x.stride(0), n, eps, N_ROW=1 if rows <= 40 else 2 if rows <= 80 else 4, N_ELEMS=4, BLOCK=256)
    return y
