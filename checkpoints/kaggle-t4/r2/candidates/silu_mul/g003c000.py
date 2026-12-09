# WHY: Changed launch geometry to handle 8 elements per thread, setting num_warps to 8 to maximize occupancy on a T4.
@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 64}, num_warps=8),
        triton.Config({"BLOCK": 128}, num_warps=8),
        triton.Config({"BLOCK": 256}, num_warps=8),
        triton.Config({"BLOCK": 512}, num_warps=8),
    ],
    key=["n"],
)
@triton.jit
def _silu_mul_kernel(G, U, O, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    start_idx = pid * BLOCK
    end_idx = min(start_idx + BLOCK, n)
    offsets = tl.arange(0, BLOCK)
    valid_mask = offsets < (end_idx - start_idx)

    g = tl.load(G + start_idx + offsets, mask=valid_mask, other=0.0).to(tl.float32)
    u = tl.load(U + start_idx + offsets, mask=valid_mask, other=0.0).to(tl.float32)
    sigmoid_g = 1.0 / (1.0 + tl.exp(-g))
    o = g * sigmoid_g * u

    tl.store(O + start_idx + offsets, o.to(O.dtype.element_ty), mask=valid_mask)

def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    block = 256
    _silu_mul_kernel[(n // block + (n % block > 0),)](g, u, out, n, BLOCK=block)
    return out
