import torch
import triton
import triton.language as tl

@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 256, "NUM_WARPS": 4}, num_warps=4),
        triton.Config({"BLOCK": 256, "NUM_WARPS": 8}, num_warps=8),
        triton.Config({"BLOCK": 512, "NUM_WARPS": 4}, num_warps=4),
        triton.Config({"BLOCK": 512, "NUM_WARPS": 8}, num_warps=8),
        triton.Config({"BLOCK": 1024, "NUM_WARPS": 4}, num_warps=4),
        triton.Config({"BLOCK": 1024, "NUM_WARPS": 8}, num_warps=8),
    ],
    key=["n"],
)
@triton.jit
def _silu_mul_kernel(G, U, O, n, BLOCK: tl.constexpr, NUM_WARPS: tl.constexpr):
    pid = tl.program_id(0)
    x_start = pid * BLOCK
    x_end = min(x_start + BLOCK, n)
    offsets = tl.arange(0, BLOCK)

    # Load data
    g = tl.load(G + x_start + offsets, mask=x_start < x_end, other=0.0).to(tl.float32)
    u = tl.load(U + x_start + offsets, mask=x_start < x_end, other=0.0).to(tl.float32)

    # Compute sigmoid and multiply
    exp_g = tl.exp(-g)
    sigmoid_g = 1 / (1 + exp_g)
    o = g * sigmoid_g * u

    # Store result
    tl.store(O + x_start + offsets, o.to(O.dtype.element_ty), mask=x_start < x_end)


def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    block = 256  # Start with a reasonable block size
    _silu_mul_kernel[(triton.cdiv(n, block),)](g, u, out, n, BLOCK=block, NUM_WARPS=4)
    return out
