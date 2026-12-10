# audit: softmax_rows

- verdict: **PASSED**
- pooled speedup: 1.497x (95% CI 1.069–2.085) vs bar 1.05x
- correct on 3/3 shapes

| shape | baseline ms | speedup | 95% CI | rounds |
|---|---|---|---|---|
| (128, 1024) | 0.0071 | 1.044x | 1.040–1.069 | 9 |
| (16, 32768) | 0.0513 | 2.086x | 2.086–2.087 | 9 |
| (1024, 127) | 0.0153 | 1.497x | 1.484–1.506 | 9 |

The pooled interval is the claim; the per-shape rows show what carries it.
