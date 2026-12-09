# Figures — r2

![summary](00_summary.png)

72 candidates · 0 shipped · 39 min. The gate: a candidate ships only when the lower bound of its 95% bootstrap CI clears 1.05×, pooled over every shape and round.

| figure | what it shows |
|---|---|
| `00_summary.png` | the claim, its interval, and the search that produced it |
| `01_search_curve.png` | every timed candidate; the step line is the best accepted |
| `02_gate.png` | each candidate's median and CI, sorted — the decision, one row each |
| `03_outcomes.png` | proposed → correct → shipped |
| `04_shapes.png` | accepted kernels per shape, which is where a pooled number can hide |

Regenerate with `python -m kernelwright.cli figures --run checkpoints/kaggle-t4/r2`.
