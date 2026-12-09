# WHY: Vectorize the load and store operations to utilize Tensor Cores more effectively.
import torch
import triton
import triton.language as tl

@triton.jit
def _silu_mul_kernel(G, U, O, n, BLOCK: tl.constexpr):
    pid = tl.program_id(0)
    base_idx = pid * BLOCK // 4
    mask_base = base_idx < n
    g_f32 = tl.load(G + base_idx * 4, mask=mask_base, other=0.0).to(tl.float32)
    u_f32 = tl.load(U + base_idx * 4, mask=mask_base, other=0.0).to(tl.float32)
    o_f32 = g_f32 * tl.sigmoid(g_f32) * u_f32
    o = o_f32.to(O.dtype.element_ty)
    tl.store(O + base_idx * 4, o, mask=mask_base)

def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    block = 4 * 1024  # Each thread handles 4 elements
    _silu_mul_kernel[(triton.cdiv(n, block),)](g, u, out, n, BLOCK=block)
    return out
