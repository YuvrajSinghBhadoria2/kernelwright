# Figures — r3

72 candidates · 4 shipped · 46 min. The gate: a candidate ships only when the lower bound of its 95% bootstrap CI clears 1.05×, pooled over every shape and round.

| figure | what it shows |
|---|---|
| `01_task_verdicts.png` | best candidate per task, with the CI the gate reads |
| `02_per_shape_audit.png` | the audited kernel per shape, latency at the end of each bar |

Regenerate with `python -m kernelwright.cli figures --run r3`.
