import torch
import triton
import triton.language as tl

@triton.autotune(
    configs=[triton.Config({"BLOCK": b}, num_warps=w)
             for b in (256, 512, 1024, 2048) for w in (4, 8)],
    key=["N"],
)
@triton.jit
def _softmax_kernel_autotune(X, Y, stride, N, BLOCK: tl.constexpr):
    row = tl.program_id(0)
    x_row = X + row * stride
    y_row = Y + row * stride
    cols = tl.arange(0, BLOCK)
    n_blocks = tl.cdiv(N, BLOCK)

    x = tl.load(x_row + cols, mask=cols < N, other=float("-inf")).to(tl.float32)
    m = tl.max(x, axis=0)
    
    exp_x_minus_m = tl.exp(x - m)
    s = tl.sum(exp_x_minus_m, axis=0)
    
    inv_s = 1.0 / s
    
    for b in range(0, n_blocks):
        offs = b * BLOCK + cols
        tl.store(y_row + offs, exp_x_minus_m * inv_s.to(Y.dtype.element_ty), mask=offs < N)

def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    rows, n = x.shape
    y = torch.empty_like(x)
    block = min(1024, triton.next_power_of_2(n))
    _softmax_kernel_autotune[(rows,)](x, y, x.stride(0), n, BLOCK=block)
    return y
