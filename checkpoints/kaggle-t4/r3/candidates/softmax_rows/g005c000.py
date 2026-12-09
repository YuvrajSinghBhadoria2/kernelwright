import torch
import triton
import triton.language as tl

# WHY: Launch geometry to handle 16 elements per thread, using 8 warps. This improves occupancy and efficiency on the T4 GPU.

@triton.autotune(
    configs=[
        triton.Config({"BLOCK": 256, "NUM_WARPS": 4}, num_stages=2),
        triton.Config({"BLOCK": 256, "NUM_WARPS": 8}, num_stages=2),
        triton.Config({"BLOCK": 512, "NUM_WARPS": 4}, num_stages=2),
        triton.Config({"BLOCK": 512, "NUM_WARPS": 8}, num_stages=2),
    ],
    key=["N"],
)
@triton.jit
def _softmax_kernel_fast(X, Y, stride, N, BLOCK: tl.constexpr, NUM_WARPS: tl.constexpr):
    row = tl.program_id(0)
    x_row = X + row * stride
    y_row = Y + row * stride
    cols = tl.arange(0, BLOCK)
    n_blocks = tl.cdiv(N, BLOCK)

    # Seed the running max from the first chunk
    x = tl.load(x_row + cols, mask=cols < N, other=float("-inf")).to(tl.float32)
    m = tl.max(x, axis=0)
    for b in range(1, n_blocks):
        offs = b * BLOCK + cols
        x = tl.load(x_row + offs, mask=offs < N, other=float("-inf")).to(tl.float32)
        m = tl.maximum(m, tl.max(x, axis=0))

    s = 0.0
    for b in range(0, n_blocks):
        offs = b * BLOCK + cols
        x = tl.load(x_row + offs, mask=offs < N, other=float("-inf")).to(tl.float32)
        s += tl.sum(tl.exp(x - m), axis=0)

    for b in range(0, n_blocks):
        offs = b * BLOCK + cols
        x = tl.load(x_row + offs, mask=offs < N, other=float("-inf")).to(tl.float32)
        y = tl.exp(x - m) / s
        tl.store(y_row + offs, y.to(Y.dtype.element_ty), mask=offs < N)

def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    rows, n = x.shape
    y = torch.empty_like(x)
    block = min(1024, triton.next_power_of_2(n))
    num_warps = 8 if block >= 512 else 4
    _softmax_kernel_fast[(rows,)](x, y, x.stride(0), n, BLOCK=block, NUM_WARPS=num_warps)
    return y
