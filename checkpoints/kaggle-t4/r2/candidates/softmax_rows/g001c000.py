# WHY: Launch geometry optimization - set BLOCK to handle 16 elements per thread, and use 8 warps per SM block to better utilize the available resources on the NVIDIA Tesla T4 GPU.

import torch
import triton
import triton.language as tl

@triton.jit
def _softmax_kernel(X, Y, stride, N, BLOCK: tl.constexpr, STRIDE: tl.constexpr):
    row = tl.program_id(0)
    x_row = X + row * stride
    y_row = Y + row * stride
    cols = tl.arange(0, BLOCK)
    
    # Initialize running max
    max_val = tl.full((BLOCK,), float("-inf"), dtype=tl.float32)
    x = tl.load(x_row + cols, mask=cols < N, other=max_val).to(tl.float32)
    max_val = tl.maximum(max_val, tl.max(x, axis=0))
    
    # Compute sum of exponentials
    exp_sum = tl.zeros((BLOCK,), dtype=tl.float32)
    for b in range(0, tl.cdiv(N, BLOCK)):
        offs = b * BLOCK + cols
        x = tl.load(x_row + offs, mask=offs < N, other=max_val).to(tl.float32)
        exp_x = tl.exp(x - max_val)
        exp_sum += exp_x
    
    # Normalize and store results
    for b in range(0, tl.cdiv(N, BLOCK)):
        offs = b * BLOCK + cols
        x = tl.load(x_row + offs, mask=offs < N, other=max_val).to(tl.float32)
        norm_val = exp_x / exp_sum
        tl.store(y_row + offs, norm_val.to(Y.dtype.element_ty), mask=offs < N)

def softmax_rows(x: torch.Tensor) -> torch.Tensor:
    rows, n = x.shape
    y = torch.empty_like(x)
    block_size = 16
    stride_size = n
    if n % block_size != 0:
        raise ValueError("N must be divisible by BLOCK_SIZE")
    _softmax_kernel[(rows,)](x, y, stride_size, n, BLOCK=block_size, STRIDE=stride_size, num_warps=8)
    return y
