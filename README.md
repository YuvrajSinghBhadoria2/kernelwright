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
  both arms equally, and the verdict is taken over *all* shapes and rounds
  pooled, so a win on one shape cannot carry a loss on another.
- **Pareto archive.** Keeps fast-but-partial candidates as parents without ever
  returning them as results.
- **Reproducible.** Every trial logs source hash, shapes, timings and the reason
  it was rejected. `--resume` continues after a session dies.

## Run

```bash
# CPU end-to-end, no GPU, exercises every gate (compile / mismatch / slow / accept)
python -m kernelwright.cli run --tasks tasks --out runs/dev --dry-run

# are the baselines worth optimising at all? 30 seconds, run this first
python -m kernelwright.cli smoke --tasks tasks
```

On a GPU:

```bash
python -m kernelwright.cli run --tasks tasks --out checkpoints/kaggle-t4 \
  --proposer transformers --model Qwen/Qwen2.5-Coder-7B-Instruct \
  --device cuda:0 --generations 6 --candidates 2 --max-minutes 480 --resume
```

`--max-minutes` stops starting new trials well before a host kills the session,
so the report is always written. `--resume` replays `trials.jsonl` and skips
everything that already has a verdict.

## Free GPU

`kaggle/` holds a notebook and a runbook for running the whole loop on Kaggle's
free `GPU T4 x2` tier: no rental, no API key, checkpoints pushed to this repo
every 15 minutes so a 12-hour cap costs at most 15 minutes. See
[`kaggle/README.md`](kaggle/README.md).

## Tests

```bash
python -m unittest discover -s tests -t .
```

Pure Python: 33 tests, no torch, no GPU. The GPU path is exercised by
`smoke` on the host.

## License

MIT
