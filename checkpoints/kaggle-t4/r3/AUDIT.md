# audit: softmax_rows

- verdict: **PASSED**
- pooled speedup: 1.481x (95% CI 1.124–2.083) vs bar 1.05x
- correct on 3/3 shapes

| shape | baseline ms | speedup | 95% CI | rounds |
|---|---|---|---|---|
| (128, 1024) | 0.0076 | 1.103x | 1.079–1.118 | 9 |
| (16, 32768) | 0.0512 | 2.083x | 2.083–2.089 | 9 |
| (1024, 127) | 0.0151 | 1.481x | 1.478–1.508 | 9 |

The pooled interval is the claim; the per-shape rows show what carries it.
