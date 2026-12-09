# WHY: autotune on the shape to find the best configuration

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
        triton.Config({"BLOCK": 2048, "NUM_WARPS": 4}, num_warps=4),
        triton.Config({"BLOCK": 2048, "NUM_WARPS": 8}, num_warps=8),
    ],
    key=["n"],
)
@triton.jit
def _silu_mul_kernel(G, U, O, n, BLOCK: tl.constexpr, NUM_WARPS: tl.constexpr):
    pid = tl.program_id(0)
    tid = tl.program_id(1)
    g_ptr = G + pid * BLOCK + tid * 4
    u_ptr = U + pid * BLOCK + tid * 4
    o_ptr = O + pid * BLOCK + tid * 4
    
    # Load 4 elements per thread
    g_elements = tl.load(g_ptr, mask=pid * BLOCK + tid * 4 < n, other=0.0).to(tl.float32)
    u_elements = tl.load(u_ptr, mask=pid * BLOCK + tid * 4 < n, other=0.0).to(tl.float32)
    
    # Apply SiLU activation
    g_sigmoid = tl.sigmoid(g_elements)
    o_elements = g_elements * g_sigmoid * u_elements
    
    # Store results back
    tl.store(o_ptr, o_elements.to(O.dtype.element_ty), mask=pid * BLOCK + tid * 4 < n)


def silu_mul(g: torch.Tensor, u: torch.Tensor) -> torch.Tensor:
    out = torch.empty_like(g)
    n = g.numel()
    num_warps = 8 if n % 2 == 0 else 4
    block = 1024
    _silu_mul_kernel[(triton.cdiv(n, block), num_warps)](g, u, out, n)
    return out
