import torch
import triton
import triton.language as tl


# WHY: Autotuning to find optimal BLOCK size and num_warps for performance.
@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 256, "NUM_WARPS": 4}, num_warps=4),
        triton.Config({"BLOCK": 256, "NUM_WARPS": 8}, num_warps=8),
        triton.Config({"BLOCK": 512, "NUM_WARPS": 4}, num_warps=4),
        triton.Config({"BLOCK": 512, "NUM_WARPS": 8}, num_warps=8),
        triton.Config({"BLOCK": 1024, "NUM_WARPS": 4}, num_warps=4),
        triton.Config({"BLOCK": 1024, "NUM_WARPS": 8}, num_warps=8),
        triton.Config({"BLOCK": 2048, "NUM_WARPS": 4}, num_warps=4),
        triton.Config({"BLOCK": 2048, "NUM_WARPS": 8}, num_warps=8),
    ],
    key=["n"],
)
@triton.jit
def _silu_mul_kernel(G, U, O, n, BLOCK: tl.constexpr, NUM_WARPS: tl.constexpr):
    pid = tl.program_id(0)
    row_start = pid * BLOCK
    row_end = min(row_start + BLOCK, n)
    row_length = row_end - row_start

    # Load data into registers
    g_reg = tl.load(G + row_start, mask=row_length > 0, other=0.0).to(tl.float32)
    u_reg = tl.load(U + row_start, mask=row_length > 0, other=0.0).to(tl.float32)

    # Compute silu * u element-wise
    o_reg = g_reg * tl.sigmoid(g_reg) * u_reg

    # Store results back to output tensor
    tl.store(O + row_start, o_reg.to(O.dtype.element_ty), mask=row_length > 0)


def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    block = 256  # Initial guess for block size, will be tuned
    _silu_mul_kernel[lambda meta: (triton.cdiv(n, meta["BLOCK"]),)](g, u, out, n, BLOCK=block)
    return out
