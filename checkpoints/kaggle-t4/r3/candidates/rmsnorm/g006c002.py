# WHY: Using autotune with specific configurations to optimize for different tensor sizes
# on NVIDIA Tesla T4. The goal is to achieve at least 1.05x speedup compared to the original kernel.

import torch
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 256, "NEMBERS_PER_THREAD": 4}, num_warps=8),
        triton.Config({"BLOCK": 512, "NEMBERS_PER_THREAD": 2}, num_warps=4),
        triton.Config({"BLOCK": 1024, "NEMBERS_PER_THREAD": 1}, num_warps=4),
    ],
    key=["N", "ELEM_PER_THREAD"],
)
@triton.jit
def _rmsnorm_kernel_fast(
    X,
    W,
    Y,
    stride,
    N,
    ELEM_PER_THREAD,
    EPSILON,
    BLOCK: tl.constexpr,
    NEMBERS_PER_THREAD: tl.constexpr,
):
    row_idx = tl.program_id(0)
    row_offset = row_idx * stride

    # Load elements for the row
    x_elements = tl.load(
        X + row_offset,
        mask=row_offset + tl.arange(0, BLOCK * NEMBERS_PER_THREAD) < (row_offset + N),
        other=0.0,
    ).to(tl.float32)

    # Compute mean squared error
    mse = tl.sum(x_elements * x_elements, axis=NEMBERS_PER_THREAD - 1)
    mse /= N

    # Compute the inverse square root of variance plus epsilon
    rsqrt_mse = tl.rsqrt(mse + EPSILON)

    # Normalize and apply weight
    normalized = x_elements * rsqrt_mse
    weighted = normalized * tl.load(W, mask=tl.arange(BLOCK * NEMBERS_PER_THREAD) < N)

    # Store results back to output tensor
    tl.store(
        Y + row_offset,
        weighted.to(Y.dtype.element_ty),
        mask=row_offset + tl.arange(0, BLOCK * NEMBERS_PER_THREAD) < (row_offset + N),
    )

def rmsnorm(x: torch.Tensor, weight: torch.Tensor, eps: float = 1e-6) -> torch.Tensor:
    rows, n = x.shape
    y = torch.empty_like(x)
    block = triton.next_power_of_2(n)
    _rmsnorm_kernel_fast[
        lambda meta: (
            triton.cdiv(rows, meta["BLOCK"]),
            meta["BLOCK"] // (meta["NEMBERS_PER_THREAD"] * 4),
        ),
        {
            "BLOCK": block,
            "NEMBERS_PER_THREAD": 4,
            "EPSILON": eps,
        },
    ](x, weight, y, x.stride(0), n, 4, eps)
    return y
