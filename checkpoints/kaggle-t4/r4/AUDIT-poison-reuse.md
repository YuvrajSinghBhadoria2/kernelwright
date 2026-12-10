# The first guard did not hold (kernel v10)

This is the audit that was supposed to prove the r4 false pass was dead. It
PASSED instead: the same candidate still scored 3.012x on the 1M shape, because
the guard pre-filled free blocks and trusted CUDA's caching allocator to hand
one to the candidate. It didn't, so `torch.empty_like` still returned memory
holding the baseline's correct answer.

The replacement poisons the allocation itself (`poisoned_allocation` in
`executor.py`), which removes the allocator from the argument. Kernel v11
re-runs this exact candidate and the r3 softmax kernel under it.

# audit: silu_mul

- verdict: **PASSED**
- pooled speedup: 1.063x (95% CI 1.059–2.997) vs bar 1.05x
- correct on 3/3 shapes

| shape | baseline ms | speedup | 95% CI | rounds |
|---|---|---|---|---|
| (1048576,) | 0.0320 | 3.012x | 2.998–3.038 | 9 |
| (11008,) | 0.0043 | 1.055x | 1.039–1.062 | 9 |
| (14336,) | 0.0043 | 1.059x | 1.051–1.062 | 9 |

The pooled interval is the claim; the per-shape rows show what carries it.
