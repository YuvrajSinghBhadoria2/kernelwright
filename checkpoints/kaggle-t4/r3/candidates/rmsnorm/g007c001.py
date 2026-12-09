import torch
import triton
import triton.language as tl


# WHY: Autotuning to find optimal BLOCK size for different row counts.
@triton.autotune(
    configs=[
        triton.Config({"BLOCK": b}, num_warps=w)
        for b in (256, 512, 1024, 2048) for w in (4, 8)
    ],
    key=["rows", "cols"],
)
@triton.jit
def _rmsnorm_autotune_kernel(X, W, Y, stride, rows, cols, eps, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    col_start = pid * BLOCK
    col_end = min(col_start + BLOCK, cols)
    mask = col_start < col_end
    x = tl.load(X + pid * stride + col_start, mask=mask, other=0.0).to(tl.float32)
    w = tl.load(W + col_start, mask=mask, other=0.0).to(tl.float32)
    sums = tl.zeros([tl.numel(w)], dtype=tl.float32)
    for i in range(BLOCK):
        sums += x[i] * x[i]
    var = tl.sum(sums, axis=0) / rows
    rstd = tl.rsqrt(var + eps)
    y = x * rstd * w
    tl.store(Y + pid * stride + col_start, y.to(Y.dtype.element_ty), mask=mask)


def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    rows, cols = x.shape
    y = torch.empty_like(x)
    # Using autotuned kernel with dynamic grid shape
    grid = lambda meta: (triton.cdiv(rows, meta["BLOCK"]),)
    _rmsnorm_autotune_kernel[grid](x, weight, y, x.stride(0), rows, cols, eps)
    return y
