import torch
import triton
import triton.language as tl

# WHY: autotune on BLOCK to find optimal configuration
@triton.autotune(
    configs=[triton.Config({"BLOCK": b}, num_warps=w)
             for b in (256, 512, 1024, 2048) for w in (4, 8)],
    key=["n"],
)
@triton.jit
def _silu_mul_kernel_fast(G, U, O, n):
    pid = tl.program_id(0)
    x = pid * BLOCK
    stride = BLOCK
    # Load gate values from global memory
    g_ptr = G + x
    g = tl.load(g_ptr, mask=x < n, other=0.0).to(tl.float32)
    
    # Load up values from global memory
    u_ptr = U + x
    u = tl.load(u_ptr, mask=x < n, other=0.0).to(tl.float32)
    
    # Compute sigmoid of gate values
    sg = 1.0 / (1.0 + tl.exp(-g))
    
    # Apply Silu activation: g * sigmoid(g) * u
    result = g * sg * u
    
    # Store the output back to global memory
    o_ptr = O + x
    tl.store(o_ptr, result.to(O.dtype.element_ty), mask=x < n)


def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    _silu_mul_kernel_fast[(triton.cdiv(n, BLOCK),)](g, u, out, n)
    return out
