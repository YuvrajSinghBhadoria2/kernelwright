# kernelwright run

- executor: `triton`  ·  proposer: `transformers`
- generations: 8  ·  candidates/gen: 3  ·  bench rounds: 5
- wall clock: 38.7 min  ·  trials: 72  ·  accepted: 0


## Per task

| task | best speedup | 95% CI | correct | gen | status |
|---|---|---|---|---|---|
| rmsnorm | – | – | – | – | no accepted candidate |
| silu_mul | 1.000x | 0.989–1.002 | 3/3 | 6 | accepted |
| softmax_rows | 1.030x | 0.975–1.554 | 3/3 | 7 | accepted |

## Why candidates were rejected

- `mismatch`: 46
- `compile`: 23
- `slow`: 3
