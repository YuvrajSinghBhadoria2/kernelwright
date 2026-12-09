import torch
import triton
import triton.language as tl


# WHY: Autotuning to find optimal BLOCK size and warp configuration.
@triton.autotune(
    configs=[
        triton.Config({"BLOCK": b, "NUM_WARPS": w}, num_warps=w)
        for b in (256, 512, 1024, 2048) for w in (4, 8)
    ],
    key=["n"],
)
@triton.jit
def _silu_mul_kernel(G, U, O, n, BLOCK: tl.constexpr, NUM_WARPS: tl.constexpr):
    pid = tl.program_id(0)
    bid = tl.program_id(1)
    off = pid * BLOCK * NUM_WARPS * 4 + bid * BLOCK + tl.arange(0, BLOCK)
    mask = off < n
    g = tl.load(G + off, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U + off, mask=mask, other=0.0).to(tl.float32)
    v = g * tl.sigmoid(g)
    o = v * u
    tl.store(O + off, o.to(O.dtype.element_ty), mask=mask)


def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    block = 1024
    num_warps = 4
    _silu_mul_kernel[(triton.cdiv(n, block * num_warps * 4), num_warps)](g, u, out, n, BLOCK=block, NUM_WARPS=num_warps)
    return out
