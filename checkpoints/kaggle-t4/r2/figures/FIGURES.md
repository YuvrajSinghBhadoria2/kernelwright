# Figures — 72 candidates, 3 tasks, 39 min, 0 accepted

![summary](00_summary.png)

Gate: a candidate ships only when the lower bound of its 95% bootstrap CI clears 1.05$\times$, pooled over every shape and round.

| figure | what it shows |
|---|---|
| `01_search_curve.png` | every measured candidate, plus the best accepted speedup as trials accumulate |
| `02_gate.png` | median vs CI lower bound — points below the horizontal line were real wins the gate refused |
| `03_outcomes.png` | the budget split across accepted / slow / mismatch / compile |
| `04_shapes.png` | accepted kernels per shape: which shape carries the pooled number |

- trials: 72  ·  accepted: 0  ·  wall clock: 39 min
- rejections: compile 23, mismatch 46, slow 3

Regenerate with `python -m kernelwright.cli figures --run checkpoints/kaggle-t4/r2 --force`.
