# kernelwright run

- executor: `triton`  ·  proposer: `transformers`
- generations: 1  ·  candidates/gen: 2  ·  bench rounds: 5
- wall clock: 1.6 min  ·  trials: 4  ·  accepted: 0


## Per task

| task | best speedup | 95% CI | correct | gen | status |
|---|---|---|---|---|---|
| silu_mul | 0.999x | 0.993–1.000 | 3/3 | 0 | accepted |
| softmax_rows | 1.007x | 0.980–1.010 | 3/3 | 0 | accepted |

## Why candidates were rejected

- `mismatch`: 2
- `slow`: 2
