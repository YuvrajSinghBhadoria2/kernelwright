# kernelwright

An evolutionary loop that rewrites Triton kernels from the inference stack and
keeps only the ones that are **correct on every shape and measurably faster** —
with the statistics to prove it.

Not a prompt-engineering demo. The hard part is the gate: a candidate ships only
when the *lower* bound of a bootstrap 95% CI on its interleaved A/B speedup
clears the bar, so thermal drift on a shared GPU cannot manufacture a win.

## Status

Work in progress. The loop runs end-to-end on CPU against a fake executor
(`--dry-run`); the real executor targets Triton on a T4-class GPU.

## Design

```
tasks/*.json ──> proposer ──> candidate source
                    ^                │
                    │                v
                 feedback      compile ──> correctness (torch reference, all shapes)
                    ^                │
                    │                v
                 archive <──── interleaved A/B timing ──> bootstrap CI ──> ship/reject
```

- **Correctness first.** Every candidate is compared against a torch reference on
  several shapes, including odd ones. A fast kernel that is wrong on `rows=17` is
  not a win.
- **Paired timing.** Rounds alternate candidate/baseline so a clock change hits
  both arms equally.
- **Pareto archive.** Keeps fast-but-partial candidates as parents without ever
  returning them as results.
- **Reproducible.** Every trial logs source hash, shapes, timings and the reason
  it was rejected. `--resume` continues after a session dies.

## Run

```bash
python -m kernelwright.cli run --tasks tasks --out runs/dev --dry-run
```

## License

MIT
