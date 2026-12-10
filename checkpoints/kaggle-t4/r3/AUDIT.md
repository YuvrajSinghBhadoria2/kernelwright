# audit: softmax_rows

- verdict: **PASSED**
- pooled speedup: 1.497x (95% CI 1.103–2.073) vs bar 1.05x
- correct on 3/3 shapes

| shape | baseline ms | speedup | 95% CI | rounds |
|---|---|---|---|---|
| (128, 1024) | 0.0071 | 1.078x | 1.061–1.102 | 9 |
| (16, 32768) | 0.0512 | 2.082x | 2.081–2.083 | 9 |
| (1024, 127) | 0.0153 | 1.497x | 1.481–1.506 | 9 |

The pooled interval is the claim; the per-shape rows show what carries it.
