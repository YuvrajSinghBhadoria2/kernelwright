import torch
import triton
import triton.language as tl

# WHY: Autotuning with specific configurations to find the optimal BLOCK size for performance

@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 256}, num_warps=4),
        triton.Config({"BLOCK": 512}, num_warps=4),
        triton.Config({"BLOCK": 1024}, num_warps=4),
        triton.Config({"BLOCK": 2048}, num_warps=4),
    ],
    key=["n"],
)
@triton.jit
def _silu_mul_kernel(G, U, O, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    g = tl.load(G + i, mask=m, other=0.0)
    u = tl.load(U + i, mask=m, other=0.0)
    sigmoid_g = 0.5 * (1.0 + tl.erf(g / 1.41421356237))
    o = g * sigmoid_g * u
    tl.store(O + i, o, mask=m)


def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    _silu_mul_kernel[lambda meta: (triton.cdiv(n, meta["BLOCK"]),)](g, u, out, n)
    return out
