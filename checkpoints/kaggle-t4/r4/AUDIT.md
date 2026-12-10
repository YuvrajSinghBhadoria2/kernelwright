# audit: silu_mul

- verdict: **FAILED (slow)**
- pooled speedup: 1.074x (95% CI 1.039–2.894) vs bar 1.05x
- correct on 3/3 shapes
- note: speedup 1.074 (95% CI 1.039-2.894) < 1.05

| shape | baseline ms | speedup | 95% CI | rounds |
|---|---|---|---|---|
| (1048576,) | 0.0321 | 2.931x | 2.902–2.934 | 9 |
| (11008,) | 0.0041 | 1.008x | 1.000–1.012 | 9 |
| (14336,) | 0.0044 | 1.074x | 1.043–1.078 | 9 |

The pooled interval is the claim; the per-shape rows show what carries it.
