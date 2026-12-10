# audit: silu_mul

- verdict: **FAILED (slow)**
- pooled speedup: 1.063x (95% CI 1.047–2.970) vs bar 1.05x
- correct on 3/3 shapes
- note: speedup 1.063 (95% CI 1.047-2.970) < 1.05

| shape | baseline ms | speedup | 95% CI | rounds |
|---|---|---|---|---|
| (1048576,) | 0.0320 | 3.012x | 2.991–3.023 | 9 |
| (11008,) | 0.0043 | 1.039x | 1.035–1.047 | 9 |
| (14336,) | 0.0044 | 1.062x | 1.047–1.070 | 9 |

The pooled interval is the claim; the per-shape rows show what carries it.
