# Figures — 4 candidates, 2 tasks, 2 min, 0 accepted

![summary](00_summary.png)

Gate: a candidate ships only when the lower bound of its 95% bootstrap CI clears 1.05$\times$, pooled over every shape and round.

| figure | what it shows |
|---|---|
| `01_search_curve.png` | every measured candidate, plus the best accepted speedup as trials accumulate |
| `02_gate.png` | median vs CI lower bound — points below the horizontal line were real wins the gate refused |
| `03_outcomes.png` | the budget split across accepted / slow / mismatch / compile |
| `04_shapes.png` | accepted kernels per shape: which shape carries the pooled number |

- trials: 4  ·  accepted: 0  ·  wall clock: 2 min
- rejections: mismatch 2, slow 2

Regenerate with `python -m kernelwright.cli figures --run checkpoints/kaggle-t4/r1 --force`.
