# WHY: Increased grid size to 1-D over the whole tensor to improve occupancy.
@triton.jit
def _silu_mul_kernel(G, U, O, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    i = pid * BLOCK + tl.arange(0, BLOCK)
    m = i < n
    g = tl.load(G + i, mask=m, other=0.0).to(tl.float32)
    u = tl.load(U + i, mask=m, other=0.0).to(tl.float32)
    o = g * tl.sigmoid(g) * u
    tl.store(O + i, o.to(O.dtype.element_ty), mask=m)

def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    block = 512
    num_blocks = (n + block - 1) // block
    _silu_mul_kernel[(num_blocks,), (block,)](g, u, out, n, BLOCK=block)
    return out
