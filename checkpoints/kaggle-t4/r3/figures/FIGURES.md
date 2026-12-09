# Figures — 72 candidates, 3 tasks, 46 min, 4 accepted

![summary](00_summary.png)

Gate: a candidate ships only when the lower bound of its 95% bootstrap CI clears 1.05$\times$, pooled over every shape and round.

| figure | what it shows |
|---|---|
| `01_search_curve.png` | every measured candidate, plus the best accepted speedup as trials accumulate |
| `02_gate.png` | median vs CI lower bound — points below the horizontal line were real wins the gate refused |
| `03_outcomes.png` | the budget split across accepted / slow / mismatch / compile |
| `04_shapes.png` | accepted kernels per shape: which shape carries the pooled number |

- trials: 72  ·  accepted: 4  ·  wall clock: 46 min
- rejections: compile 3, mismatch 50, slow 15

Regenerate with `python -m kernelwright.cli figures --run checkpoints/kaggle-t4/r3 --force`.
