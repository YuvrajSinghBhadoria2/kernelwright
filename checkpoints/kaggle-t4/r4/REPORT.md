# kernelwright run

- executor: `triton`  ·  proposer: `transformers`
- generations: 8  ·  candidates/gen: 3  ·  bench rounds: 5
- wall clock: 23.7 min  ·  trials: 48  ·  accepted: 0


## Per task

| task | speedup | 95% CI | correct | gen | status |
|---|---|---|---|---|---|
| rmsnorm | – | – | – | – | nothing correct was measured |
| silu_mul | 1.078x | 1.047–3.040 | 3/3 | 6 | rejected: CI lower bound 1.047 < 1.05 |

## Why candidates were rejected

- `mismatch`: 33
- `slow`: 11
- `compile`: 4
