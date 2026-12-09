# WHY: Autotune to find optimal BLOCK size
@triton.autotune(
    configs=[triton.Config({"BLOCK": b}, num_warps=w)
             for b in (256, 512, 1024, 2048) for w in (4, 8)],
    key=["n"],
)
@triton.jit
def _silu_mul_kernel(G, U, O, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    row = tl.program_id(1)
    col = pid % (BLOCK // 4)
    base = pid * (BLOCK // 4) + row * (n // (BLOCK // 4)) + col
    mask = base < n
    g = tl.load(G + base, mask=mask, other=0.0).to(tl.float32)
    u = tl.load(U + base, mask=mask, other=0.0).to(tl.float32)
    o = g * tl.sigmoid(g) * u
    tl.store(O + base, o.to(O.dtype.element_ty), mask=mask)

def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    block = 1024
    _silu_mul_kernel[(triton.cdiv(n, block), 1)][(block // 4,)](g, u, out, n)
    return out
