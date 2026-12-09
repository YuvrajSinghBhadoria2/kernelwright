import torch
import triton
import triton.language as tl

# WHY: Autotuning to find the best configuration for the given GPU architecture.
@triton.autotune(
    configs=[
        triton.Config({"BLOCK": b}, num_warps=w) for b in (256, 512, 1024, 2048) for w in (4, 8)
    ],
    key=["n"],
)
@triton.jit
def _silu_mul_kernel_autotuned(G, U, O, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    mask = i < n
    g = tl.load(G + i, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U + i, mask=mask, other=0.0).to(tl.float32)
    s = tl.sigmoid(g)
    o = g * s * u
    tl.store(O + i, o.to(O.dtype.element_ty), mask=mask)


def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    block = 256  # Starting with a reasonable guess based on autotuning configurations.
    _silu_mul_kernel_autotuned[(triton.cdiv(n, block),)](g, u, out, n)
    return out
